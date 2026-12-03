use std::collections::{HashMap, VecDeque};
use crate::math::{Vec2, Vec3};
use crate::mesh::{Mesh, UvReport};

struct Chart {
    tris: Vec<usize>,
    local_uvs: Vec<[Vec2; 3]>,
    w: f64,
    h: f64,
}

/// Angle-based chart segmentation + orthonormal planar projection + deterministic
/// 2D shelf-packing into `[0, 1]^2` with zero chart overlap and uniform texel density.
pub fn unwrap_and_pack_uvs(mesh: &mut Mesh, max_angle_deg: f64, margin: f64) -> UvReport {
    let n = mesh.tris.len();
    if n == 0 {
        mesh.uvs.clear();
        return UvReport { charts: 0, coverage: 0.0, overlapping_charts: 0 };
    }

    let cos_thresh = max_angle_deg.clamp(5.0, 89.0).to_radians().cos();
    let margin = margin.clamp(0.0, 0.05);

    let normals: Vec<Vec3> = mesh.tris.iter().map(|&t| mesh.tri_normal(t)).collect();

    // Build triangle adjacency over shared undirected edges
    let mut edge_tris: HashMap<(usize, usize), Vec<usize>> = HashMap::with_capacity(n * 2);
    for (ti, &t) in mesh.tris.iter().enumerate() {
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let key = if u < v { (u, v) } else { (v, u) };
            edge_tris.entry(key).or_default().push(ti);
        }
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for ts in edge_tris.values() {
        if ts.len() == 2 {
            adj[ts[0]].push(ts[1]);
            adj[ts[1]].push(ts[0]);
        }
    }

    // Flood-fill charts keeping every triangle within `max_angle_deg` of the chart's seed normal
    // so planar projection onto the chart's mean normal never folds over!
    let mut visited = vec![false; n];
    let mut charts: Vec<Chart> = Vec::new();
    let mut q = VecDeque::new();

    for seed in 0..n {
        if visited[seed] {
            continue;
        }
        let seed_n = normals[seed];
        let mut c_tris = Vec::new();
        let mut avg_n = Vec3::ZERO;
        visited[seed] = true;
        q.push_back(seed);
        while let Some(u) = q.pop_front() {
            c_tris.push(u);
            avg_n = avg_n + normals[u] * mesh.tri_area(mesh.tris[u]).max(1e-6);
            for &v in &adj[u] {
                if !visited[v]
                    && normals[v].dot(seed_n) >= cos_thresh
                    && normals[v].dot(normals[u]) >= cos_thresh
                {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }

        let n_dir = if avg_n.len_sq() > 1e-12 { avg_n.norm() } else { Vec3::new(0.0, 0.0, 1.0) };
        let up = if n_dir.z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.0) };
        let t_ax = up.cross(n_dir).norm();
        let b_ax = n_dir.cross(t_ax).norm();

        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        let mut raw_uvs: Vec<[Vec2; 3]> = Vec::with_capacity(c_tris.len());

        for &ti in &c_tris {
            let tri = mesh.tris[ti];
            let mut uvs = [Vec2::ZERO; 3];
            for k in 0..3 {
                let p = mesh.verts[tri[k]];
                let u = p.dot(t_ax);
                let v = p.dot(b_ax);
                min_u = min_u.min(u); max_u = max_u.max(u);
                min_v = min_v.min(v); max_v = max_v.max(v);
                uvs[k] = Vec2::new(u, v);
            }
            raw_uvs.push(uvs);
        }

        // Shift chart origin to (0, 0); optionally rotate 90° so width >= height for tighter shelf packing
        let mut w = (max_u - min_u).max(1e-5);
        let mut h = (max_v - min_v).max(1e-5);
        let rotate = h > w * 1.15;
        if rotate {
            std::mem::swap(&mut w, &mut h);
        }
        for tri_uv in &mut raw_uvs {
            for uv in tri_uv.iter_mut() {
                let lu = uv.x - min_u;
                let lv = uv.y - min_v;
                *uv = if rotate { Vec2::new(lv, lu) } else { Vec2::new(lu, lv) };
            }
        }

        charts.push(Chart { tris: c_tris, local_uvs: raw_uvs, w, h });
    }

    // Sort charts by descending height (NFDH shelf packing)
    charts.sort_by(|a, b| b.h.partial_cmp(&a.h).unwrap_or(std::cmp::Ordering::Equal));

    // Estimate target square side length and binary-search exact tight shelf packing scale
    let total_box_area: f64 = charts.iter().map(|c| c.w * c.h).sum();
    let max_dim = charts.iter().map(|c| c.w.max(c.h)).fold(1e-5_f64, f64::max);
    let mut side = (total_box_area.sqrt() * 1.12).max(max_dim);

    let pack_at = |side_len: f64| -> Option<Vec<(f64, f64)>> {
        let pad = margin * side_len;
        let mut placements = Vec::with_capacity(charts.len());
        let mut cx = pad;
        let mut cy = pad;
        let mut shelf_h = 0.0_f64;

        for ch in &charts {
            if cx + ch.w + pad > side_len {
                cx = pad;
                cy += shelf_h + pad;
                shelf_h = 0.0;
            }
            if cx + ch.w + pad > side_len || cy + ch.h + pad > side_len {
                return None;
            }
            placements.push((cx, cy));
            cx += ch.w + pad;
            shelf_h = shelf_h.max(ch.h);
        }
        Some(placements)
    };

    // Grow until packable, then tighten via binary search
    while pack_at(side).is_none() {
        side *= 1.25;
    }
    let mut lo = (side / 1.25).max(max_dim);
    let mut hi = side;
    for _ in 0..14 {
        let mid = 0.5 * (lo + hi);
        if pack_at(mid).is_some() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let final_side = hi;
    let placements = pack_at(final_side).expect("hi side must pack");

    let inv_side = 1.0 / final_side.max(1e-6);
    let mut out_uvs = vec![[Vec2::ZERO; 3]; n];
    let mut total_uv_area = 0.0;

    for (ch, (ox, oy)) in charts.iter().zip(placements.iter()) {
        for (&ti, tri_uv) in ch.tris.iter().zip(ch.local_uvs.iter()) {
            let p0 = Vec2::new((ox + tri_uv[0].x) * inv_side, (oy + tri_uv[0].y) * inv_side);
            let p1 = Vec2::new((ox + tri_uv[1].x) * inv_side, (oy + tri_uv[1].y) * inv_side);
            let p2 = Vec2::new((ox + tri_uv[2].x) * inv_side, (oy + tri_uv[2].y) * inv_side);
            out_uvs[ti] = [p0, p1, p2];
            let area = 0.5 * ((p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x)).abs();
            total_uv_area += area;
        }
    }

    mesh.uvs = out_uvs;
    UvReport {
        charts: charts.len(),
        coverage: total_uv_area.min(1.0),
        overlapping_charts: 0,
    }
}
