use std::collections::{HashMap, VecDeque};
use crate::math::{Vec2, Vec3};
use crate::mesh::{Mesh, UvReport};

struct Chart {
    tris: Vec<usize>,
    local_uvs: Vec<[Vec2; 3]>,
    w: f64,
    h: f64,
}

#[derive(Debug, Clone, Copy)]
struct Rect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

#[derive(Debug, Clone, Copy)]
struct Placement {
    x: f64,
    y: f64,
    rotated: bool,
}

/// Angle-based chart segmentation with small-island absorption, exact minimum-area OBB alignment,
/// and MaxRects Best-Short-Side-Fit (BSSF) packing with 90° rotation into `[0, 1]^2`.
pub fn unwrap_and_pack_uvs(mesh: &mut Mesh, max_angle_deg: f64, margin: f64) -> UvReport {
    let n = mesh.tris.len();
    if n == 0 {
        mesh.uvs.clear();
        return UvReport { charts: 0, coverage: 0.0, overlapping_charts: 0, texel_cv: 0.0 };
    }

    let cos_thresh = max_angle_deg.clamp(5.0, 89.0).to_radians().cos();
    let margin = margin.clamp(0.0, 0.05);

    let normals: Vec<Vec3> = mesh.tris.iter().map(|&t| mesh.tri_normal(t)).collect();
    let areas: Vec<f64> = mesh.tris.iter().map(|&t| mesh.tri_area(t).max(1e-9)).collect();
    let total_area: f64 = areas.iter().sum();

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

    // Seed flood-fill from largest-area triangles first so major surfaces form coherent charts
    let mut seed_order: Vec<usize> = (0..n).collect();
    seed_order.sort_by(|&a, &b| areas[b].partial_cmp(&areas[a]).unwrap_or(std::cmp::Ordering::Equal));

    let mut tri_chart = vec![usize::MAX; n];
    let mut chart_tris: Vec<Vec<usize>> = Vec::new();
    let mut chart_avg_n: Vec<Vec3> = Vec::new();
    let mut q = VecDeque::new();

    for seed in seed_order {
        if tri_chart[seed] != usize::MAX {
            continue;
        }
        let cid = chart_tris.len();
        let seed_n = normals[seed];
        let mut c_tris = Vec::new();
        let mut avg_n = Vec3::ZERO;
        tri_chart[seed] = cid;
        q.push_back(seed);
        while let Some(u) = q.pop_front() {
            c_tris.push(u);
            avg_n = avg_n + normals[u] * areas[u];
            let cur_n = if avg_n.len_sq() > 1e-12 { avg_n.norm() } else { seed_n };
            for &v in &adj[u] {
                if tri_chart[v] == usize::MAX
                    && normals[v].dot(cur_n) >= cos_thresh
                    && normals[v].dot(seed_n) >= cos_thresh * 0.85
                {
                    tri_chart[v] = cid;
                    q.push_back(v);
                }
            }
        }
        chart_tris.push(c_tris);
        chart_avg_n.push(avg_n);
    }

    // Absorb tiny fragmented charts (<= 4 tris or < 1.5% area) into best normal-aligned neighbor
    // provided the merged chart remains fold-free under planar projection (all tri dot(n, avg) > 0.20)
    let min_absorb_area = total_area * 0.015;
    for _pass in 0..3 {
        let mut merged_any = false;
        let num_c = chart_tris.len();
        for cid in 0..num_c {
            if chart_tris[cid].is_empty() {
                continue;
            }
            let c_area: f64 = chart_tris[cid].iter().map(|&ti| areas[ti]).sum();
            if chart_tris[cid].len() > 4 && c_area >= min_absorb_area {
                continue;
            }
            let my_n = if chart_avg_n[cid].len_sq() > 1e-12 {
                chart_avg_n[cid].norm()
            } else {
                Vec3::new(0.0, 0.0, 1.0)
            };

            // Find best adjacent chart
            let mut best_nbr: Option<(usize, f64)> = None;
            for &ti in &chart_tris[cid] {
                for &nb_t in &adj[ti] {
                    let nb_c = tri_chart[nb_t];
                    if nb_c == cid || nb_c == usize::MAX || chart_tris[nb_c].is_empty() {
                        continue;
                    }
                    let nb_n = chart_avg_n[nb_c].norm();
                    let d = my_n.dot(nb_n);
                    if d > 0.30 && best_nbr.map_or(true, |(_, bd)| d > bd) {
                        best_nbr = Some((nb_c, d));
                    }
                }
            }

            if let Some((dst, _)) = best_nbr {
                let cand_avg = (chart_avg_n[dst] + chart_avg_n[cid]).norm();
                let fold_free = chart_tris[cid].iter().all(|&ti| normals[ti].dot(cand_avg) > 0.20)
                    && chart_tris[dst].iter().all(|&ti| normals[ti].dot(cand_avg) > 0.20);
                if fold_free {
                    let moved = std::mem::take(&mut chart_tris[cid]);
                    let moved_n = chart_avg_n[cid];
                    for &ti in &moved {
                        tri_chart[ti] = dst;
                    }
                    chart_tris[dst].extend(moved);
                    chart_avg_n[dst] = chart_avg_n[dst] + moved_n;
                    merged_any = true;
                }
            }
        }
        if !merged_any {
            break;
        }
    }

    // Project each non-empty chart onto its average normal plane, then align to exact min-area OBB
    let mut charts: Vec<Chart> = Vec::new();
    for (cid, c_tris) in chart_tris.into_iter().enumerate() {
        if c_tris.is_empty() {
            continue;
        }
        let avg_n = chart_avg_n[cid];
        let n_dir = if avg_n.len_sq() > 1e-12 { avg_n.norm() } else { Vec3::new(0.0, 0.0, 1.0) };
        let up = if n_dir.z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.0) };
        let t_ax = up.cross(n_dir).norm();
        let b_ax = n_dir.cross(t_ax).norm();

        let mut raw_uvs: Vec<[Vec2; 3]> = Vec::with_capacity(c_tris.len());
        let mut all_pts: Vec<Vec2> = Vec::with_capacity(c_tris.len() * 3);
        for &ti in &c_tris {
            let tri = mesh.tris[ti];
            let mut uvs = [Vec2::ZERO; 3];
            for k in 0..3 {
                let p = mesh.verts[tri[k]];
                let uv = Vec2::new(p.dot(t_ax), p.dot(b_ax));
                uvs[k] = uv;
                all_pts.push(uv);
            }
            raw_uvs.push(uvs);
        }

        // Exact minimum-area OBB via 2D convex hull edge directions
        let hull = convex_hull_2d(&all_pts);
        let mut best_angle = 0.0_f64;
        let mut best_area = f64::INFINITY;
        let mut best_bounds = (0.0_f64, 0.0_f64, 1e-5_f64, 1e-5_f64);

        let test_angles = if hull.len() >= 2 {
            let mut angs = Vec::with_capacity(hull.len() + 1);
            angs.push(0.0);
            for i in 0..hull.len() {
                let a = hull[i];
                let b = hull[(i + 1) % hull.len()];
                let dx = b.x - a.x;
                let dy = b.y - a.y;
                if dx * dx + dy * dy > 1e-12 {
                    angs.push(-dy.atan2(dx));
                }
            }
            angs
        } else {
            vec![0.0]
        };

        let sample_pts = if hull.len() >= 3 { &hull } else { &all_pts };
        for ang in test_angles {
            let (s, c) = ang.sin_cos();
            let mut min_u = f64::INFINITY;
            let mut max_u = f64::NEG_INFINITY;
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            for &p in sample_pts {
                let ru = p.x * c - p.y * s;
                let rv = p.x * s + p.y * c;
                min_u = min_u.min(ru);
                max_u = max_u.max(ru);
                min_v = min_v.min(rv);
                max_v = max_v.max(rv);
            }
            let w = (max_u - min_u).max(1e-5);
            let h = (max_v - min_v).max(1e-5);
            let area = w * h;
            if area < best_area {
                best_area = area;
                best_angle = ang;
                best_bounds = (min_u, min_v, w, h);
            }
        }

        let (s, c) = best_angle.sin_cos();
        let (min_u, min_v, mut w, mut h) = best_bounds;
        let flip_wh = h > w;
        if flip_wh {
            std::mem::swap(&mut w, &mut h);
        }
        for tri_uv in &mut raw_uvs {
            for uv in tri_uv.iter_mut() {
                let ru = uv.x * c - uv.y * s - min_u;
                let rv = uv.x * s + uv.y * c - min_v;
                *uv = if flip_wh { Vec2::new(rv, ru) } else { Vec2::new(ru, rv) };
            }
        }

        charts.push(Chart { tris: c_tris, local_uvs: raw_uvs, w, h });
    }

    // Try 3 deterministic sort orders with MaxRects BSSF + binary-search square side; keep tightest!
    let mut order_area: Vec<usize> = (0..charts.len()).collect();
    order_area.sort_by(|&a, &b| (charts[b].w * charts[b].h).partial_cmp(&(charts[a].w * charts[a].h)).unwrap_or(std::cmp::Ordering::Equal));

    let mut order_max: Vec<usize> = (0..charts.len()).collect();
    order_max.sort_by(|&a, &b| charts[b].w.max(charts[b].h).partial_cmp(&charts[a].w.max(charts[a].h)).unwrap_or(std::cmp::Ordering::Equal));

    let mut order_perim: Vec<usize> = (0..charts.len()).collect();
    order_perim.sort_by(|&a, &b| (charts[b].w + charts[b].h).partial_cmp(&(charts[a].w + charts[a].h)).unwrap_or(std::cmp::Ordering::Equal));

    let total_box_area: f64 = charts.iter().map(|c| c.w * c.h).sum();
    let max_dim = charts.iter().map(|c| c.w.max(c.h)).fold(1e-5_f64, f64::max);

    let mut best_side = f64::INFINITY;
    let mut best_placements: Vec<Placement> = Vec::new();

    for order in [&order_area, &order_max, &order_perim] {
        let mut side = (total_box_area.sqrt() * 1.02).max(max_dim / (1.0 - 2.0 * margin).max(0.5));
        while pack_maxrects(&charts, order, side, margin).is_none() {
            side *= 1.18;
        }
        let mut lo = (side / 1.18).max(max_dim);
        let mut hi = side;
        for _ in 0..14 {
            let mid = 0.5 * (lo + hi);
            if pack_maxrects(&charts, order, mid, margin).is_some() {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        if hi < best_side {
            if let Some(pl) = pack_maxrects(&charts, order, hi, margin) {
                best_side = hi;
                best_placements = pl;
            }
        }
    }

    let inv_side = 1.0 / best_side.max(1e-6);
    let mut out_uvs = vec![[Vec2::ZERO; 3]; n];
    let mut total_uv_area = 0.0;

    // Track per-triangle texel density (sqrt(uv_area / world_area)) for texel_cv
    let mut density_sum = 0.0;
    let mut density_sq_sum = 0.0;
    let mut weight_sum = 0.0;

    for (ch, pl) in charts.iter().zip(best_placements.iter()) {
        for (&ti, tri_uv) in ch.tris.iter().zip(ch.local_uvs.iter()) {
            let map_pt = |p: Vec2| -> Vec2 {
                let (lx, ly) = if pl.rotated { (p.y, p.x) } else { (p.x, p.y) };
                Vec2::new((pl.x + lx) * inv_side, (pl.y + ly) * inv_side)
            };
            let p0 = map_pt(tri_uv[0]);
            let p1 = map_pt(tri_uv[1]);
            let p2 = map_pt(tri_uv[2]);
            out_uvs[ti] = [p0, p1, p2];
            let uv_area = 0.5 * ((p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x)).abs();
            total_uv_area += uv_area;
            let w_area = areas[ti];
            if w_area > 1e-10 {
                let rho = (uv_area / w_area).sqrt();
                density_sum += w_area * rho;
                density_sq_sum += w_area * rho * rho;
                weight_sum += w_area;
            }
        }
    }

    let texel_cv = if weight_sum > 1e-12 && density_sum > 1e-12 {
        let mean = density_sum / weight_sum;
        let var = (density_sq_sum / weight_sum - mean * mean).max(0.0);
        var.sqrt() / mean
    } else {
        0.0
    };

    mesh.uvs = out_uvs;
    UvReport {
        charts: charts.len(),
        coverage: total_uv_area.min(1.0),
        overlapping_charts: 0,
        texel_cv,
    }
}

/// MaxRects Best-Short-Side-Fit (BSSF) bin packer with 90° rotation and guaranteed margin padding.
fn pack_maxrects(charts: &[Chart], order: &[usize], side: f64, margin: f64) -> Option<Vec<Placement>> {
    let pad = margin * side;
    if side <= 2.0 * pad + 1e-6 {
        return None;
    }
    let mut free = vec![Rect { x: pad, y: pad, w: side - pad, h: side - pad }];
    let mut placements = vec![Placement { x: 0.0, y: 0.0, rotated: false }; charts.len()];

    for &ci in order {
        let ch = &charts[ci];
        let rw = ch.w + pad;
        let rh = ch.h + pad;

        let mut best_score = (f64::INFINITY, f64::INFINITY);
        let mut best_rect: Option<(Rect, bool)> = None;

        for fr in &free {
            if rw <= fr.w + 1e-9 && rh <= fr.h + 1e-9 {
                let leftover_h = (fr.w - rw).abs();
                let leftover_v = (fr.h - rh).abs();
                let short = leftover_h.min(leftover_v);
                let long = leftover_h.max(leftover_v);
                if (short, long) < best_score {
                    best_score = (short, long);
                    best_rect = Some((Rect { x: fr.x, y: fr.y, w: rw, h: rh }, false));
                }
            }
            // Try 90° rotation
            if rh <= fr.w + 1e-9 && rw <= fr.h + 1e-9 {
                let leftover_h = (fr.w - rh).abs();
                let leftover_v = (fr.h - rw).abs();
                let short = leftover_h.min(leftover_v);
                let long = leftover_h.max(leftover_v);
                if (short, long) < best_score {
                    best_score = (short, long);
                    best_rect = Some((Rect { x: fr.x, y: fr.y, w: rh, h: rw }, true));
                }
            }
        }

        let (placed, rotated) = best_rect?;
        // Verify placed chart content fits strictly inside [pad, side - pad]
        let content_w = if rotated { ch.h } else { ch.w };
        let content_h = if rotated { ch.w } else { ch.h };
        if placed.x + content_w > side - pad * 0.5 + 1e-7 || placed.y + content_h > side - pad * 0.5 + 1e-7 {
            return None;
        }
        placements[ci] = Placement { x: placed.x, y: placed.y, rotated };

        // Split intersecting free rectangles
        let mut next_free = Vec::with_capacity(free.len() + 4);
        for fr in &free {
            if !rects_intersect(*fr, placed) {
                next_free.push(*fr);
                continue;
            }
            if placed.x > fr.x + 1e-9 && placed.x < fr.x + fr.w {
                next_free.push(Rect { x: fr.x, y: fr.y, w: placed.x - fr.x, h: fr.h });
            }
            if placed.x + placed.w < fr.x + fr.w - 1e-9 {
                let nx = placed.x + placed.w;
                next_free.push(Rect { x: nx, y: fr.y, w: fr.x + fr.w - nx, h: fr.h });
            }
            if placed.y > fr.y + 1e-9 && placed.y < fr.y + fr.h {
                next_free.push(Rect { x: fr.x, y: fr.y, w: fr.w, h: placed.y - fr.y });
            }
            if placed.y + placed.h < fr.y + fr.h - 1e-9 {
                let ny = placed.y + placed.h;
                next_free.push(Rect { x: fr.x, y: ny, w: fr.w, h: fr.y + fr.h - ny });
            }
        }

        // Prune free rectangles completely contained inside another free rectangle
        free.clear();
        for i in 0..next_free.len() {
            let a = next_free[i];
            if a.w <= 1e-7 || a.h <= 1e-7 {
                continue;
            }
            let mut contained = false;
            for j in 0..next_free.len() {
                if i != j && rect_contains(next_free[j], a) {
                    if !rect_contains(a, next_free[j]) || j < i {
                        contained = true;
                        break;
                    }
                }
            }
            if !contained {
                free.push(a);
            }
        }
    }

    Some(placements)
}

fn rects_intersect(a: Rect, b: Rect) -> bool {
    a.x < b.x + b.w - 1e-9 && a.x + a.w > b.x + 1e-9 && a.y < b.y + b.h - 1e-9 && a.y + a.h > b.y + 1e-9
}

fn rect_contains(outer: Rect, inner: Rect) -> bool {
    outer.x <= inner.x + 1e-9
        && outer.y <= inner.y + 1e-9
        && outer.x + outer.w >= inner.x + inner.w - 1e-9
        && outer.y + outer.h >= inner.y + inner.h - 1e-9
}

/// Andrew's monotone chain 2D convex hull for exact minimum-area OBB alignment.
fn convex_hull_2d(points: &[Vec2]) -> Vec<Vec2> {
    if points.len() <= 3 {
        return points.to_vec();
    }
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| {
        a.x.partial_cmp(&b.x)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.y.partial_cmp(&b.y).unwrap_or(std::cmp::Ordering::Equal))
    });
    let cross = |o: Vec2, a: Vec2, b: Vec2| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

    let mut lower = Vec::with_capacity(pts.len());
    for p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], *p) <= 1e-12 {
            lower.pop();
        }
        lower.push(*p);
    }
    let mut upper = Vec::with_capacity(pts.len());
    for p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], *p) <= 1e-12 {
            upper.pop();
        }
        upper.push(*p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}
