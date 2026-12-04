use crate::hull_policy::{extract_plane_features, score_plane, SPLIT_FRACS};
use crate::math::{pca_axes, Aabb, Vec3};
use crate::mesh::{ConvexHull, HullReport, Mesh};
use crate::parallel::{fx_map, fx_set, par_ranges};

/// Exact 3D incremental Quickhull (zero external crates).
/// Computes a strictly convex, outward-oriented watertight triangle mesh enclosing `points`,
/// capped at `max_verts` (PhysX/Godot/Unreal `UCX_` compatibility, e.g. `32` vertices/hull).
pub fn compute_convex_hull(points: &[Vec3], max_verts: usize, name: impl Into<String>) -> Option<ConvexHull> {
    let max_verts = max_verts.clamp(4, 256);
    if points.len() < 4 {
        return None;
    }

    // Deduplicate near-identical points (FxHash for 3x faster dedup)
    let mut pts: Vec<Vec3> = Vec::with_capacity(points.len());
    let mut seen = fx_set::<(i64, i64, i64)>(points.len());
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

    // Orient tetrahedron so all 4 faces point strictly outward from interior centroid `inner_c`
    let inner_c = (pts[i0] + pts[i1] + pts[i2] + pts[i3]) * 0.25;
    let mut faces: Vec<[usize; 3]> = if (pts[i3] - pts[i0]).dot(n012) > 0.0 {
        vec![[i0, i2, i1], [i0, i1, i3], [i1, i2, i3], [i2, i0, i3]]
    } else {
        vec![[i0, i1, i2], [i0, i3, i1], [i1, i3, i2], [i2, i3, i0]]
    };

    let mut raw_bb = Aabb::empty();
    for &p in &pts {
        raw_bb.expand(p);
    }
    let diag = raw_bb.size().len().max(1e-4);
    if best_h < diag * 5e-4 {
        return None;
    }
    // Scale-relative tolerances: keep every dihedral strictly convex by > 1e-5*diag so f32
    // GLB quantization (~1.2e-7*diag) can NEVER flip a convex hull edge into a micro-concavity!
    let insert_eps = (diag * 4e-4).max(1e-4);
    let strict_margin = (diag * 1e-5).max(1e-6);
    let vis_eps = (diag * 1e-9).max(1e-11);

    let face_plane = |f: [usize; 3]| -> (Vec3, f64) {
        let a = pts[f[0]];
        let n = (pts[f[1]] - a).cross(pts[f[2]] - a).norm();
        (n, n.dot(a))
    };

    let mut used_count = 4usize;
    let mut rejects = 0usize;
    let mut active: Vec<usize> = (0..pts.len())
        .filter(|&i| i != i0 && i != i1 && i != i2 && i != i3)
        .collect();

    // Step 2: Incrementally insert the farthest exterior point (up to `max_verts` hull vertices),
    // enforcing simple-cycle horizon topology and f32-safe strict outward convexity at every step.
    while used_count < max_verts && !active.is_empty() && rejects < 16 {
        let planes: Vec<(Vec3, f64)> = faces.iter().map(|&f| face_plane(f)).collect();

        // Find globally farthest point outside any face while pruning interior points
        let mut best_pt: Option<usize> = None;
        let mut best_dist = insert_eps;
        let mut next_active = Vec::with_capacity(active.len());
        for &pi in &active {
            let p = pts[pi];
            let mut max_outside = 0.0_f64;
            for &(n, d) in &planes {
                let dist = n.dot(p) - d;
                if dist > max_outside {
                    max_outside = dist;
                }
            }
            if max_outside > insert_eps {
                next_active.push(pi);
                if max_outside > best_dist {
                    best_dist = max_outside;
                    best_pt = Some(pi);
                }
            }
        }
        active = next_active;

        let Some(p_idx) = best_pt else { break };
        active.retain(|&i| i != p_idx);
        let p = pts[p_idx];

        // Collect all faces visible from `p` (strictly positive distance)
        let mut visible = vec![false; faces.len()];
        let mut vis_cnt = 0usize;
        for (fi, &(n, d)) in planes.iter().enumerate() {
            if n.dot(p) - d > vis_eps {
                visible[fi] = true;
                vis_cnt += 1;
            }
        }
        if vis_cnt == 0 {
            continue;
        }

        // Expand visible set to absorb any nearly-coplanar face touching the horizon so the
        // horizon is a single simple closed cycle with strictly convex dihedral margins!
        let mut horizon = extract_horizon(&faces, &visible);
        for _expand in 0..8 {
            if is_simple_cycle(&horizon)
                && new_faces_valid(&pts, &horizon, p_idx, inner_c, &faces, &visible, &planes, strict_margin)
            {
                break;
            }
            let mut expanded = false;
            for (fi, &f) in faces.iter().enumerate() {
                if visible[fi] {
                    continue;
                }
                let touches_hor = horizon.iter().any(|&(u, v)| {
                    (f[0] == v && f[1] == u) || (f[1] == v && f[2] == u) || (f[2] == v && f[0] == u)
                });
                if !touches_hor {
                    continue;
                }
                let (n, d) = planes[fi];
                if n.dot(p) - d > -strict_margin * 4.0 {
                    visible[fi] = true;
                    vis_cnt += 1;
                    expanded = true;
                }
            }
            if !expanded {
                break;
            }
            horizon = extract_horizon(&faces, &visible);
        }

        // Strict topological & geometric safety gate
        if vis_cnt >= faces.len()
            || !is_simple_cycle(&horizon)
            || !new_faces_valid(&pts, &horizon, p_idx, inner_c, &faces, &visible, &planes, strict_margin)
        {
            rejects += 1;
            continue;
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
        used_count += 1;
    }

    // Compact hull vertices to only those referenced by surviving faces
    let mut remap = fx_map::<usize, usize>(faces.len());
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

    let vol = vol6 / 6.0;
    if vol < diag * diag * diag * 1e-6 {
        return None;
    }

    Some(ConvexHull {
        name: name.into(),
        part_name: None,
        verts: h_verts,
        tris: h_tris,
        volume: vol,
        aabb: bb,
    })
}

fn extract_horizon(faces: &[[usize; 3]], visible: &[bool]) -> Vec<(usize, usize)> {
    // Since convex hulls are capped at <=256 verts (typically <=32 verts / <=60 faces),
    // flat linear scans stay completely in L1 cache and avoid HashMap/HashSet allocation churn.
    let mut vis_edges: Vec<(usize, usize)> = Vec::with_capacity(faces.len() * 3);
    for (fi, &f) in faces.iter().enumerate() {
        if visible[fi] {
            vis_edges.push((f[0], f[1]));
            vis_edges.push((f[1], f[2]));
            vis_edges.push((f[2], f[0]));
        }
    }
    let mut horizon = Vec::with_capacity(vis_edges.len());
    for &(u, v) in &vis_edges {
        if !vis_edges.contains(&(v, u)) {
            horizon.push((u, v));
        }
    }
    horizon
}

/// Verify that directed `horizon` edges form a single simple closed cycle (every vertex has
/// out-degree 1, in-degree 1, and one connected component of length >= 3).
fn is_simple_cycle(horizon: &[(usize, usize)]) -> bool {
    let n = horizon.len();
    if n < 3 {
        return false;
    }
    for i in 0..n {
        let (u, v) = horizon[i];
        if u == v {
            return false;
        }
        for j in (i + 1)..n {
            if horizon[j].0 == u || horizon[j].1 == v {
                return false;
            }
        }
    }
    let start = horizon[0].0;
    let mut cur = start;
    let mut steps = 0usize;
    while let Some(&(_, nxt)) = horizon.iter().find(|&&(u, _)| u == cur) {
        cur = nxt;
        steps += 1;
        if cur == start {
            return steps == n;
        }
        if steps > n {
            return false;
        }
    }
    false
}

/// Verify that every stitched horizon triangle `[u, v, p_idx]` is non-degenerate, faces outward
/// from `inner_c`, and forms a strictly convex dihedral (with `strict_margin`) with every
/// surviving adjacent face AND all surviving hull vertices.
fn new_faces_valid(
    pts: &[Vec3],
    horizon: &[(usize, usize)],
    p_idx: usize,
    inner_c: Vec3,
    faces: &[[usize; 3]],
    visible: &[bool],
    planes: &[(Vec3, f64)],
    strict_margin: f64,
) -> bool {
    let mut hull_verts: Vec<usize> = Vec::with_capacity(32);
    for (fi, &f) in faces.iter().enumerate() {
        if !visible[fi] {
            for &x in &f {
                if !hull_verts.contains(&x) {
                    hull_verts.push(x);
                }
            }
        }
    }
    let p = pts[p_idx];
    for &(u, v) in horizon {
        let a = pts[u];
        let b = pts[v];
        let cr = (b - a).cross(p - a);
        let len = cr.len();
        let max_e = (b - a).len().max((p - a).len()).max((p - b).len()).max(1e-9);
        // Reject razor-thin sliver triangles whose normal could tilt under f32 GLB quantization
        if len < 1e-9 || (len / max_e) < strict_margin * 25.0 {
            return false;
        }
        let n = cr / len;
        let d = n.dot(a);
        if d - n.dot(inner_c) <= strict_margin {
            return false;
        }
        // Find adjacent non-visible face containing directed edge (v, u)
        let mut adj_opt = None;
        for (fi, &f) in faces.iter().enumerate() {
            if visible[fi] {
                continue;
            }
            if f[0] == v && f[1] == u {
                adj_opt = Some((fi, f[2]));
                break;
            } else if f[1] == v && f[2] == u {
                adj_opt = Some((fi, f[0]));
                break;
            } else if f[2] == v && f[0] == u {
                adj_opt = Some((fi, f[1]));
                break;
            }
        }
        let Some((adj_fi, w)) = adj_opt else {
            return false;
        };
        // Both sides of the horizon edge must form a strictly convex dihedral (immune to f32 rounding)
        if n.dot(pts[w]) - d > -strict_margin {
            return false;
        }
        let (n_adj, d_adj) = planes[adj_fi];
        if n_adj.dot(p) - d_adj > -strict_margin {
            return false;
        }
        // Global convexity check: no surviving hull vertex (including adjacent horizon vertices!)
        // may lie outside the new plane, guaranteeing convex cone-to-cone dihedrals around `p_idx`.
        for &hv in &hull_verts {
            if hv != u && hv != v && n.dot(pts[hv]) - d > 1e-9 {
                return false;
            }
        }
    }
    true
}

/// Build candidate split normals for a partition: world X/Y/Z plus deduplicated PCA principal axes.
pub fn candidate_axes(pts: &[Vec3]) -> Vec<(Vec3, bool)> {
    let mut axes: Vec<(Vec3, bool)> = vec![
        (Vec3::new(1.0, 0.0, 0.0), false),
        (Vec3::new(0.0, 1.0, 0.0), false),
        (Vec3::new(0.0, 0.0, 1.0), false),
    ];
    for pa in pca_axes(pts) {
        if !axes.iter().any(|(a, _)| a.dot(pa).abs() > 0.97) {
            axes.push((pa, true));
        }
    }
    axes
}

/// Exact Sutherland-Hodgman clipping of a 3D triangle against an arbitrary plane `p.dot(normal) = cut`.
/// Appends exact clipped sub-triangles to `left_tris` (`<= 0`) and `right_tris` (`>= 0`) and
/// collects all clipped vertices for tight child hulls with zero bleed-back across parent splits!
pub fn split_tris_by_plane(
    tris: &[[Vec3; 3]],
    normal: Vec3,
    cut: f64,
) -> (Vec<[Vec3; 3]>, Vec<[Vec3; 3]>, Vec<Vec3>, Vec<Vec3>) {
    let mut l_tris = Vec::with_capacity(tris.len());
    let mut r_tris = Vec::with_capacity(tris.len());
    let mut l_pts = Vec::with_capacity(tris.len() * 2);
    let mut r_pts = Vec::with_capacity(tris.len() * 2);

    let mut l_poly = [Vec3::ZERO; 4];
    let mut r_poly = [Vec3::ZERO; 4];

    for &v in tris {
        let d = [v[0].dot(normal) - cut, v[1].dot(normal) - cut, v[2].dot(normal) - cut];
        let mut lc = 0usize;
        let mut rc = 0usize;

        for k in 0..3 {
            let a = v[k];
            let b = v[(k + 1) % 3];
            let da = d[k];
            let db = d[(k + 1) % 3];
            if da <= 0.0 && lc < 4 {
                l_poly[lc] = a;
                lc += 1;
            }
            if da >= 0.0 && rc < 4 {
                r_poly[rc] = a;
                rc += 1;
            }
            if (da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0) {
                let t = da / (da - db);
                let mid = a + (b - a) * t;
                if lc < 4 {
                    l_poly[lc] = mid;
                    lc += 1;
                }
                if rc < 4 {
                    r_poly[rc] = mid;
                    rc += 1;
                }
            }
        }

        if lc == 3 {
            l_tris.push([l_poly[0], l_poly[1], l_poly[2]]);
            l_pts.extend_from_slice(&l_poly[..3]);
        } else if lc == 4 {
            l_tris.push([l_poly[0], l_poly[1], l_poly[2]]);
            l_tris.push([l_poly[0], l_poly[2], l_poly[3]]);
            l_pts.extend_from_slice(&l_poly[..4]);
        }

        if rc == 3 {
            r_tris.push([r_poly[0], r_poly[1], r_poly[2]]);
            r_pts.extend_from_slice(&r_poly[..3]);
        } else if rc == 4 {
            r_tris.push([r_poly[0], r_poly[1], r_poly[2]]);
            r_tris.push([r_poly[0], r_poly[2], r_poly[3]]);
            r_pts.extend_from_slice(&r_poly[..4]);
        }
    }

    (l_tris, r_tris, l_pts, r_pts)
}

/// CoACD / V-HACD-style recursive concavity-guided convex collision hull decomposition.
/// Probes both world axes and PCA principal axes on exact clipped child geometry so arbitrarily
/// rotated concave meshes split tightly with zero vertex bleed-back across parent cut planes.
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
        clipped_tris: Vec<[Vec3; 3]>,
        pts: Vec<Vec3>,
        hull: ConvexHull,
    }

    let root_tris: Vec<[Vec3; 3]> = mesh
        .tris
        .iter()
        .map(|&t| [mesh.verts[t[0]], mesh.verts[t[1]], mesh.verts[t[2]]])
        .collect();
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
        clipped_tris: root_tris,
        pts: mesh.verts.clone(),
        hull: root_hull,
    }];

    // Track lowest-volume hull set seen so speculative multi-step cavity splits can NEVER worsen concavity
    let mut best_vol: f64 = parts.iter().map(|p| p.hull.volume).sum();
    let mut best_hulls: Vec<ConvexHull> = parts.iter().map(|p| p.hull.clone()).collect();

    // Non-myopic MCTS-distilled `int8` policy-guided splitting loop:
    // 1) Score all candidate (part, axis, frac) planes in microseconds using the 1.2KB `int8` MLP.
    // 2) Run exact Sutherland-Hodgman clip + Quickhull ONLY on the Top-K policy-ranked planes!
    // 3) If greedy 1-step gain stalls on a hollow cavity (e.g. open-top enclosure/mug), allow
    //    the policy's highest-ranked wall-peeling split so subsequent steps unlock the cavity,
    //    keeping `best_hulls` as an atomic safety rollback if no downstream volume drop occurs.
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
        let rem_budget_frac = (max_hulls - parts.len()) as f64 / max_hulls as f64;

        struct ScoredCand {
            pi: usize,
            axis: Vec3,
            cut: f64,
            score: f64,
        }

        let mut cands: Vec<ScoredCand> = Vec::with_capacity(parts.len() * 42);
        for (pi, part) in parts.iter().enumerate() {
            if part.clipped_tris.len() < 8 {
                continue;
            }
            let axes = candidate_axes(&part.pts);
            let part_vol = part.hull.volume.max(1e-9);
            let part_vol_share = part_vol / total_hv.max(1e-9);

            let mut spans: Vec<(Vec3, bool, f64, f64)> = Vec::with_capacity(axes.len());
            let mut max_span = 1e-4_f64;
            for &(axis, is_pca) in &axes {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for &p in &part.hull.verts {
                    let proj = p.dot(axis);
                    lo = lo.min(proj);
                    hi = hi.max(proj);
                }
                let span = hi - lo;
                if span >= 1e-4 {
                    max_span = max_span.max(span);
                    spans.push((axis, is_pca, lo, span));
                }
            }

            for &(axis, is_pca, lo, span) in &spans {
                for &frac in &SPLIT_FRACS {
                    let cut = lo + span * frac;
                    let feat = extract_plane_features(
                        &part.clipped_tris,
                        axis,
                        is_pca,
                        frac,
                        lo,
                        span,
                        max_span,
                        part_vol,
                        part_vol_share,
                        cur_concavity,
                        rem_budget_frac,
                    );
                    let score = score_plane(&feat);
                    cands.push(ScoredCand { pi, axis, cut, score });
                }
            }
        }

        if cands.is_empty() {
            break;
        }
        cands.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));

        // Evaluate exact clip + Quickhull on top-K policy-ranked planes in parallel (strict deterministic order!)
        let eval_k = if parts.len() == 1 { 8 } else { 6 };
        let top_cands: Vec<ScoredCand> = cands.into_iter().take(eval_k).collect();
        let total_part_tris: usize = parts.iter().map(|p| p.clipped_tris.len()).sum();
        let eval_results: Vec<Option<(usize, f64, f64, Part, Part)>> = if total_part_tris >= 120 {
            par_ranges(top_cands.len(), 1, |cs, ce| {
                let mut loc = Vec::with_capacity(ce - cs);
                for cand in &top_cands[cs..ce] {
                    let part = &parts[cand.pi];
                    let (lt, rt, lp, rp) = split_tris_by_plane(&part.clipped_tris, cand.axis, cand.cut);
                    if lt.len() < 4 || rt.len() < 4 || lp.len() < 4 || rp.len() < 4 {
                        loc.push(None);
                        continue;
                    }
                    let Some(lh) = compute_convex_hull(&lp, max_verts_per_hull, "tmp_l") else {
                        loc.push(None);
                        continue;
                    };
                    let Some(rh) = compute_convex_hull(&rp, max_verts_per_hull, "tmp_r") else {
                        loc.push(None);
                        continue;
                    };
                    let min_child_vol = part.hull.volume * 2e-3;
                    if lh.volume < min_child_vol || rh.volume < min_child_vol {
                        loc.push(None);
                        continue;
                    }
                    let gain = part.hull.volume - (lh.volume + rh.volume);
                    loc.push(Some((
                        cand.pi,
                        gain,
                        cand.score,
                        Part { clipped_tris: lt, pts: lp, hull: lh },
                        Part { clipped_tris: rt, pts: rp, hull: rh },
                    )));
                }
                loc
            })
            .into_iter()
            .flatten()
            .collect()
        } else {
            top_cands
                .iter()
                .map(|cand| {
                    let part = &parts[cand.pi];
                    let (lt, rt, lp, rp) = split_tris_by_plane(&part.clipped_tris, cand.axis, cand.cut);
                    if lt.len() < 4 || rt.len() < 4 || lp.len() < 4 || rp.len() < 4 {
                        return None;
                    }
                    let lh = compute_convex_hull(&lp, max_verts_per_hull, "tmp_l")?;
                    let rh = compute_convex_hull(&rp, max_verts_per_hull, "tmp_r")?;
                    let min_child_vol = part.hull.volume * 2e-3;
                    if lh.volume < min_child_vol || rh.volume < min_child_vol {
                        return None;
                    }
                    let gain = part.hull.volume - (lh.volume + rh.volume);
                    Some((
                        cand.pi,
                        gain,
                        cand.score,
                        Part { clipped_tris: lt, pts: lp, hull: lh },
                        Part { clipped_tris: rt, pts: rp, hull: rh },
                    ))
                })
                .collect()
        };

        let mut best_gain = 1e-4 * total_hv;
        let mut best_choice: Option<(usize, Part, Part)> = None;
        let mut best_lookahead_score = -1.0_f64;
        let mut best_lookahead: Option<(usize, Part, Part)> = None;

        for res in eval_results.into_iter().flatten() {
            let (pi, gain, score, left, right) = res;
            let part = &parts[pi];
            if gain > best_gain {
                best_gain = gain;
                best_choice = Some((pi, left, right));
            } else if best_choice.is_none()
                && cur_concavity > max_concavity
                && parts.len() + 2 <= max_hulls
                && left.hull.volume + right.hull.volume <= part.hull.volume * 1.005
                && score > best_lookahead_score
            {
                best_lookahead_score = score;
                best_lookahead = Some((pi, left, right));
            }
        }

        if let Some((pi, left, right)) = best_choice.or(best_lookahead) {
            parts.swap_remove(pi);
            parts.push(left);
            parts.push(right);
            let new_hv: f64 = parts.iter().map(|p| p.hull.volume).sum();
            if new_hv < best_vol - 1e-6 * best_vol {
                best_vol = new_hv;
                best_hulls = parts.iter().map(|p| p.hull.clone()).collect();
            }
        } else {
            break;
        }
    }

    // Sort best hulls deterministically by centroid and name `UCX_<name>_01..`
    best_hulls.sort_by(|a, b| {
        let ca = a.aabb.center();
        let cb = b.aabb.center();
        ca.x.partial_cmp(&cb.x)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ca.z.partial_cmp(&cb.z).unwrap_or(std::cmp::Ordering::Equal))
    });

    let mut hulls = Vec::with_capacity(best_hulls.len());
    let mut total_hull_volume = 0.0;
    let mut max_v = 0usize;
    for (idx, mut h) in best_hulls.into_iter().enumerate() {
        h.name = format!("UCX_{}_{:02}", mesh.name, idx + 1);
        total_hull_volume += h.volume;
        max_v = max_v.max(h.verts.len());
        hulls.push(h);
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

/// Multi-part / articulated convex hull decomposition: decomposes each named sub-part in `mesh`
/// independently so moving parts (lids, doors, linkages, bolts) never get fused into shared hulls.
/// Names hulls `UCX_<part_name>_01..` and populates `ConvexHull::part_name`.
pub fn decompose_convex_hulls_per_part(
    mesh: &Mesh,
    max_hulls_total: usize,
    max_concavity: f64,
    max_verts_per_hull: usize,
) -> HullReport {
    let part_ids = mesh.used_part_ids();
    if part_ids.len() <= 1 {
        return decompose_convex_hulls(mesh, max_hulls_total, max_concavity, max_verts_per_hull);
    }

    let n_parts = part_ids.len();
    let total_budget = max_hulls_total.max(n_parts);

    // Extract each sub-part and estimate its single-hull concavity gap to allocate extra hulls smartly
    let mut sub_meshes: Vec<(String, Mesh, f64)> = Vec::with_capacity(n_parts);
    let mut total_gap = 0.0_f64;
    let mut total_mesh_vol = 0.0_f64;
    for pid in part_ids {
        let sub = mesh.extract_part_mesh(pid);
        if sub.tris.len() < 4 {
            continue;
        }
        let mvol = sub.signed_volume().abs().max(1e-9);
        let hvol = compute_convex_hull(&sub.verts, max_verts_per_hull, "probe")
            .map(|h| h.volume)
            .unwrap_or(mvol);
        let gap = (hvol - mvol).max(0.0);
        total_gap += gap;
        total_mesh_vol += mvol;
        sub_meshes.push((sub.name.clone(), sub, gap));
    }

    if sub_meshes.is_empty() {
        return decompose_convex_hulls(mesh, max_hulls_total, max_concavity, max_verts_per_hull);
    }

    // Allocate 1 base hull per part + distribute remaining budget proportionally to concavity gap
    let extra = total_budget.saturating_sub(sub_meshes.len());
    let mut budgets: Vec<usize> = vec![1; sub_meshes.len()];
    if extra > 0 && total_gap > 1e-9 {
        let mut assigned = 0usize;
        let mut remainders: Vec<(usize, f64)> = Vec::with_capacity(sub_meshes.len());
        for (i, (_, _, gap)) in sub_meshes.iter().enumerate() {
            let exact = (extra as f64) * (*gap / total_gap);
            let floor_v = exact.floor() as usize;
            budgets[i] += floor_v;
            assigned += floor_v;
            remainders.push((i, exact - floor_v as f64));
        }
        remainders.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for &(i, _) in remainders.iter().take(extra.saturating_sub(assigned)) {
            budgets[i] += 1;
        }
    }

    let mut all_hulls = Vec::new();
    let mut total_hull_volume = 0.0_f64;
    let mut max_v = 0usize;

    for ((pname, sub, _), budget) in sub_meshes.into_iter().zip(budgets.into_iter()) {
        let hr = decompose_convex_hulls(&sub, budget, max_concavity, max_verts_per_hull);
        for mut h in hr.hulls {
            h.part_name = Some(pname.clone());
            total_hull_volume += h.volume;
            max_v = max_v.max(h.verts.len());
            all_hulls.push(h);
        }
    }

    let concavity_ratio = if total_hull_volume > 1e-9 && total_mesh_vol > 1e-9 {
        ((total_hull_volume - total_mesh_vol) / total_hull_volume).max(0.0)
    } else {
        0.0
    };

    HullReport {
        hulls: all_hulls,
        total_hull_volume,
        mesh_volume: total_mesh_vol,
        concavity_ratio,
        max_verts_per_hull: max_v,
    }
}
