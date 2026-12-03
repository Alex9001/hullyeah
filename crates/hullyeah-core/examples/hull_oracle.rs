//! Offline 2-ply MCTS-style lookahead oracle for training Hullyeah's `int8` convex split policy.
//! Adds ZERO bytes to production `hullyeah` / `hullyeah-mcp` / `hullyeah.wasm` binaries.
//!
//! Usage: `hull_oracle <mesh1.glb|obj|stl> [mesh2 ...]` -> writes CSV rows to stdout:
//!   `group_id,target,f0,f1,...,f15`

use std::env;
use std::fs;
use std::io::{self, BufWriter, Write};

use hullyeah_core::hull::{candidate_axes, compute_convex_hull, split_tris_by_plane};
use hullyeah_core::hull_policy::{extract_plane_features, SPLIT_FRACS};
use hullyeah_core::io::{parse_glb, parse_obj, parse_stl};
use hullyeah_core::math::Vec3;
use hullyeah_core::mesh::ConvexHull;
use hullyeah_core::repair::{
    decimate_qem, fill_holes, fix_normals, normalize, prune_components, repair_non_manifold, weld,
};

struct OraclePart {
    clipped_tris: Vec<[Vec3; 3]>,
    pts: Vec<Vec3>,
    hull: ConvexHull,
}

fn hull_surface_area(h: &ConvexHull) -> f64 {
    let mut a = 0.0;
    for &t in &h.tris {
        let p0 = h.verts[t[0]];
        let p1 = h.verts[t[1]];
        let p2 = h.verts[t[2]];
        a += 0.5 * (p1 - p0).cross(p2 - p0).len();
    }
    a
}

fn tris_surface_area(tris: &[[Vec3; 3]]) -> f64 {
    let mut a = 0.0;
    for &t in tris {
        a += 0.5 * (t[1] - t[0]).cross(t[2] - t[0]).len();
    }
    a
}

/// Fast 1-step best volume reduction for a child partition (used for 2-ply lookahead scoring).
fn best_child_1step_gain(tris: &[[Vec3; 3]], pts: &[Vec3], hull: &ConvexHull, max_verts: usize) -> f64 {
    if tris.len() < 8 || hull.volume < 1e-8 {
        return 0.0;
    }
    let axes = candidate_axes(pts);
    let mut best = 0.0_f64;
    for &(axis, _) in axes.iter().take(4) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &p in &hull.verts {
            let proj = p.dot(axis);
            lo = lo.min(proj);
            hi = hi.max(proj);
        }
        let span = hi - lo;
        if span < 1e-4 {
            continue;
        }
        for &frac in &[0.15, 0.35, 0.50, 0.65, 0.85] {
            let cut = lo + span * frac;
            let (lt, rt, lp, rp) = split_tris_by_plane(tris, axis, cut);
            if lt.len() < 4 || rt.len() < 4 || lp.len() < 4 || rp.len() < 4 {
                continue;
            }
            let Some(lh) = compute_convex_hull(&lp, max_verts, "l2") else { continue };
            let Some(rh) = compute_convex_hull(&rp, max_verts, "r2") else { continue };
            let g = (hull.volume - (lh.volume + rh.volume)).max(0.0);
            if g > best {
                best = g;
            }
        }
    }
    best
}

fn process_mesh(path: &str, group_base: &mut usize, out: &mut BufWriter<io::StdoutLock>) -> Result<(), String> {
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

    let mesh_vol = mesh.signed_volume().abs();
    if mesh.tris.len() < 8 || mesh_vol < 1e-8 {
        return Ok(());
    }

    let max_hulls = 8usize;
    let max_verts = 32usize;
    let root_tris: Vec<[Vec3; 3]> = mesh
        .tris
        .iter()
        .map(|&t| [mesh.verts[t[0]], mesh.verts[t[1]], mesh.verts[t[2]]])
        .collect();
    let Some(root_hull) = compute_convex_hull(&mesh.verts, max_verts, "root") else {
        return Ok(());
    };

    let mut parts = vec![OraclePart {
        clipped_tris: root_tris,
        pts: mesh.verts.clone(),
        hull: root_hull,
    }];

    for _step in 0..(max_hulls - 1) {
        let total_hv: f64 = parts.iter().map(|p| p.hull.volume).sum();
        let cur_concavity = ((total_hv - mesh_vol) / total_hv.max(1e-9)).max(0.0);
        if cur_concavity <= 0.05 {
            break;
        }
        let rem_budget_frac = (max_hulls - parts.len()) as f64 / max_hulls as f64;

        // Pick the largest-volume partition (with >=8 tris) as the oracle expansion target
        let Some((pi, part)) = parts
            .iter()
            .enumerate()
            .filter(|(_, p)| p.clipped_tris.len() >= 8)
            .max_by(|(_, a), (_, b)| a.hull.volume.partial_cmp(&b.hull.volume).unwrap_or(std::cmp::Ordering::Equal))
        else {
            break;
        };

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

        let group_id = *group_base;
        *group_base += 1;

        let mut best_score = -1.0_f64;
        let mut best_split: Option<(OraclePart, OraclePart)> = None;
        let mut rows: Vec<(f64, [f64; 16])> = Vec::with_capacity(spans.len() * SPLIT_FRACS.len());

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
                let (lt, rt, lp, rp) = split_tris_by_plane(&part.clipped_tris, axis, cut);
                if lt.len() < 4 || rt.len() < 4 || lp.len() < 4 || rp.len() < 4 {
                    rows.push((0.0, feat));
                    continue;
                }
                let Some(lh) = compute_convex_hull(&lp, max_verts, "l") else {
                    rows.push((0.0, feat));
                    continue;
                };
                let Some(rh) = compute_convex_hull(&rp, max_verts, "r") else {
                    rows.push((0.0, feat));
                    continue;
                };

                // 1-step direct normalized volume gain
                let gain1 = ((part_vol - (lh.volume + rh.volume)) / part_vol).max(0.0);

                // 2-ply lookahead volume gain on child parts
                let g2_l = best_child_1step_gain(&lt, &lp, &lh, max_verts);
                let g2_r = best_child_1step_gain(&rt, &rp, &rh, max_verts);
                let gain2 = ((g2_l + g2_r) / part_vol).max(0.0);

                // Cavity wall-peeling progress bonus: rewards peeling off a solid thin wall
                // (`child_vol < 0.30 * part_vol` with high surface tightness) on deeply concave shells!
                let mut peel_bonus = 0.0_f64;
                if cur_concavity > 0.18 && lh.volume + rh.volume <= part_vol * 1.005 {
                    let check_wall = |tris: &[[Vec3; 3]], h: &ConvexHull| -> f64 {
                        let vr = h.volume / part_vol;
                        if vr > 0.02 && vr < 0.32 {
                            let ha = hull_surface_area(h).max(1e-8);
                            let ta = tris_surface_area(tris);
                            let tight = (ta / ha).clamp(0.0, 1.0);
                            if tight > 0.62 {
                                return 0.14 * tight * (1.0 - vr);
                            }
                        }
                        0.0
                    };
                    peel_bonus = check_wall(&lt, &lh).max(check_wall(&rt, &rh));
                }

                let score = (gain1 + 0.70 * gain2 + peel_bonus).clamp(0.0, 1.0);
                rows.push((score, feat));

                if score > best_score && lh.volume + rh.volume <= part_vol * 1.01 {
                    best_score = score;
                    best_split = Some((
                        OraclePart { clipped_tris: lt, pts: lp, hull: lh },
                        OraclePart { clipped_tris: rt, pts: rp, hull: rh },
                    ));
                }
            }
        }

        // Emit group rows only if there is real ranking signal (max score > 0.005)
        if best_score > 0.005 {
            for (y, f) in rows {
                let _ = write!(out, "{group_id},{y:.6}");
                for v in f {
                    let _ = write!(out, ",{v:.5}");
                }
                let _ = writeln!(out);
            }
        }

        if let Some((left, right)) = best_split {
            if best_score > 0.005 {
                parts.swap_remove(pi);
                parts.push(left);
                parts.push(right);
                continue;
            }
        }
        break;
    }

    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: hull_oracle <mesh1> [mesh2 ...]");
        std::process::exit(2);
    }
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let mut group_id = 0usize;
    for path in &args {
        if let Err(e) = process_mesh(path, &mut group_id, &mut out) {
            eprintln!("warn: {path}: {e}");
        }
    }
    let _ = out.flush();
}
