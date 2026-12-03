//! Pure-Rust zero-dependency `int8`-quantized micro-MLP policy for non-myopic convex
//! hull split-plane pre-ranking (MCTS / 2-ply lookahead distilled from Forma CAD/scan meshes).
//!
//! Zero external crates, ~1.3 KB weights, ~15 us inference, bit-exact across native & WASM.

use crate::math::{Aabb, Vec3};

pub const NUM_FEATURES: usize = 16;

/// Candidate cut fractions covering both thin cavity walls (`0.12`/`0.88`) and interior bisections.
pub const SPLIT_FRACS: [f64; 7] = [0.12, 0.22, 0.35, 0.50, 0.65, 0.78, 0.88];

/// Extract 16 cheap O(T) geometric & topological features for candidate plane `p.dot(axis) = cut`
/// on `tris` in a single linear pass (no triangle clipping or Quickhull required).
#[allow(clippy::too_many_arguments)]
pub fn extract_plane_features(
    tris: &[[Vec3; 3]],
    axis: Vec3,
    is_pca: bool,
    frac: f64,
    lo: f64,
    span: f64,
    max_span: f64,
    part_hull_vol: f64,
    part_vol_share: f64,
    cur_concavity: f64,
    remaining_budget_frac: f64,
) -> [f64; NUM_FEATURES] {
    let cut = lo + span * frac;
    let slab_half = (span * 0.06).max(1e-5);
    let wall_half = (span * 0.04).max(1e-5);

    // Orthonormal 2D basis on the cut plane for cross-section void/fill estimation
    let up = if axis.z.abs() < 0.9 {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let u_ax = up.cross(axis).norm();
    let v_ax = axis.cross(u_ax).norm();

    let mut total_area = 0.0_f64;
    let mut left_area = 0.0_f64;
    let mut cross_area = 0.0_f64;
    let mut slab_area = 0.0_f64;
    let mut wall_align_area = 0.0_f64;
    let mut left_cnt = 0usize;
    let mut right_cnt = 0usize;

    let mut part_bb = Aabb::empty();
    let mut left_bb = Aabb::empty();
    let mut right_bb = Aabb::empty();

    // 2D cross-section bounds (overall part projection vs straddling intersection points)
    let mut part_u_min = f64::INFINITY;
    let mut part_u_max = f64::NEG_INFINITY;
    let mut part_v_min = f64::INFINITY;
    let mut part_v_max = f64::NEG_INFINITY;
    let mut cross_u_min = f64::INFINITY;
    let mut cross_u_max = f64::NEG_INFINITY;
    let mut cross_v_min = f64::INFINITY;
    let mut cross_v_max = f64::NEG_INFINITY;

    for &t in tris {
        let e1 = t[1] - t[0];
        let e2 = t[2] - t[0];
        let cr = e1.cross(e2);
        let area = 0.5 * cr.len();
        if area < 1e-12 {
            continue;
        }
        let n = cr / (2.0 * area);
        total_area += area;

        let d0 = t[0].dot(axis) - cut;
        let d1 = t[1].dot(axis) - cut;
        let d2 = t[2].dot(axis) - cut;
        let dc = (d0 + d1 + d2) / 3.0;

        for &p in &t {
            part_bb.expand(p);
            let pu = p.dot(u_ax);
            let pv = p.dot(v_ax);
            part_u_min = part_u_min.min(pu);
            part_u_max = part_u_max.max(pu);
            part_v_min = part_v_min.min(pv);
            part_v_max = part_v_max.max(pv);
        }

        if dc <= 0.0 {
            left_area += area;
            left_cnt += 1;
        } else {
            right_cnt += 1;
        }
        if dc.abs() <= slab_half {
            slab_area += area;
        }
        if dc.abs() <= wall_half && n.dot(axis).abs() > 0.82 {
            wall_align_area += area;
        }

        let has_neg = d0 < 0.0 || d1 < 0.0 || d2 < 0.0;
        let has_pos = d0 > 0.0 || d1 > 0.0 || d2 > 0.0;
        if has_neg && has_pos {
            cross_area += area;
        }

        // Track clipped AABBs on left and right + cross-section intersection bounds
        let ds = [d0, d1, d2];
        for k in 0..3 {
            let a = t[k];
            let b = t[(k + 1) % 3];
            let da = ds[k];
            let db = ds[(k + 1) % 3];
            if da <= 0.0 {
                left_bb.expand(a);
            }
            if da >= 0.0 {
                right_bb.expand(a);
            }
            if (da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0) {
                let alpha = da / (da - db);
                let mid = a + (b - a) * alpha;
                left_bb.expand(mid);
                right_bb.expand(mid);
                let mu = mid.dot(u_ax);
                let mv = mid.dot(v_ax);
                cross_u_min = cross_u_min.min(mu);
                cross_u_max = cross_u_max.max(mu);
                cross_v_min = cross_v_min.min(mv);
                cross_v_max = cross_v_max.max(mv);
            }
        }
    }

    let tot_a = total_area.max(1e-9);
    let tot_c = (left_cnt + right_cnt).max(1) as f64;
    let part_aabb_v = part_bb.volume().max(1e-9);
    let left_aabb_v = left_bb.volume();
    let right_aabb_v = right_bb.volume();
    let hull_v = part_hull_vol.max(1e-9);

    let aabb_gain = ((part_aabb_v - (left_aabb_v + right_aabb_v)) / part_aabb_v).clamp(-0.5, 1.0);
    let part_cs_area = ((part_u_max - part_u_min).max(1e-5)) * ((part_v_max - part_v_min).max(1e-5));
    let cross_cs_area = if cross_u_min <= cross_u_max && cross_v_min <= cross_v_max {
        ((cross_u_max - cross_u_min).max(0.0)) * ((cross_v_max - cross_v_min).max(0.0))
    } else {
        0.0
    };
    let cross_fill = (cross_cs_area / part_cs_area).clamp(0.0, 1.0);

    // Compact thin-slab indicator: high when one side is a narrow dense wall slab
    let min_vol_ratio = (left_aabb_v.min(right_aabb_v) / hull_v).clamp(0.0, 2.0);
    let wall_align_frac = (wall_align_area / tot_a).clamp(0.0, 1.0);
    let slab_density = (slab_area / tot_a).clamp(0.0, 1.0);

    [
        frac.clamp(0.0, 1.0),
        ((frac - 0.5).abs() * 2.0).clamp(0.0, 1.0),
        (span / max_span.max(1e-6)).clamp(0.0, 1.0),
        if is_pca { 1.0 } else { 0.0 },
        (left_area / tot_a).clamp(0.0, 1.0),
        (cross_area / tot_a).clamp(0.0, 1.0),
        (left_cnt.min(right_cnt) as f64 / tot_c).clamp(0.0, 0.5) * 2.0,
        slab_density,
        wall_align_frac,
        (left_aabb_v / hull_v).clamp(0.0, 2.0) * 0.5,
        (right_aabb_v / hull_v).clamp(0.0, 2.0) * 0.5,
        aabb_gain,
        cross_fill,
        (min_vol_ratio * 0.5).clamp(0.0, 1.0),
        cur_concavity.clamp(0.0, 1.0),
        (part_vol_share * 0.5 + remaining_budget_frac * 0.5).clamp(0.0, 1.0),
    ]
}

/// Score a candidate split plane using the compiled-in `int8` MLP (`16 -> 32 -> 16 -> 1`).
/// Trained on 1031 disjoint 2-ply Forma oracle groups (37695 labeled planes).
/// Val Top-4 recall: 76.0% (mean regret 0.0168) · Weight footprint: 1248 bytes.
const W1: [i8; 512] = [
    93, 99, -2, 97, 1, 46, -27, 75, 99, -46, 89, 22, 97, 26, 49, 7,
    71, 14, -43, 23, -42, -11, -37, 61, -73, -42, -26, -55, 9, -91, 83, -78,
    77, 11, -11, 62, 27, 65, 33, -27, 29, -19, 63, 127, 41, -23, 111, 22,
    100, -38, -41, -25, -25, 121, 69, 88, -7, 37, 82, -85, 53, -37, 8, 29,
    20, -32, 69, -67, -60, -74, 62, 12, 48, -84, -105, -53, -97, 22, 42, 62,
    -54, -55, 27, -18, 49, -42, 49, -89, -65, 27, 21, -58, 47, 64, -71, -69,
    74, -43, -43, -89, -63, 13, -23, -77, -11, -74, -87, -57, -91, -70, 82, 8,
    28, -86, -60, -31, 14, -81, -40, -55, 0, -34, -6, -62, -63, -54, -31, -73,
    89, -23, 101, 29, -63, 65, -1, -15, -66, -80, 54, 23, 38, -49, 104, -50,
    -34, 12, 28, 61, 66, -85, 2, -57, -28, -85, 69, -94, 37, 15, 17, -69,
    104, 22, 38, -68, 57, -12, -11, 97, 36, -33, -25, 12, 58, 3, -54, -5,
    -57, 35, 90, -78, 36, 49, 39, -20, 62, 60, 59, 23, -25, 31, 22, -13,
    62, 75, 5, -20, 11, -14, 44, 28, -61, -29, 102, 79, -13, -36, -9, -76,
    -33, 67, 85, 33, -102, -26, -16, 102, 55, -40, 55, -24, -28, 51, -48, -1,
    -65, 73, 92, 40, -49, -88, -57, 81, 50, 93, 55, 39, 11, -80, -102, -70,
    29, -53, -27, -53, -25, -73, -67, 23, -28, 49, -36, -75, -24, -51, -36, -96,
    31, -82, 25, 23, 45, -89, 44, -64, 16, 66, -33, -25, -39, -98, 22, -113,
    59, 58, 107, -20, -67, 9, 78, -87, -13, -53, 24, 4, -51, -4, -32, 84,
    70, -21, -17, -38, -90, -96, 28, -57, -65, -14, -37, -36, -4, -26, -38, -51,
    -53, 87, -16, 35, -13, 30, 107, 66, -59, 57, 99, 33, 89, 109, -18, 42,
    -93, 12, 73, 46, -120, -35, -70, -117, -9, -40, 75, -46, -20, -91, 43, -72,
    -29, 44, -57, -27, -29, -28, -63, -94, -61, -68, 78, -64, -67, 1, 5, 35,
    81, 57, -73, 17, 70, -9, -28, 97, -10, -41, -56, 34, 42, 42, 54, -59,
    -77, -1, 104, 63, -39, -17, -42, -37, 35, 60, 104, -45, 56, -42, 83, 89,
    -18, 61, -97, -41, 32, -40, -22, -56, 49, 28, 24, -48, -88, 5, 6, -64,
    2, 89, 43, 17, -5, -42, -78, -11, -52, 45, -37, -62, 118, 9, 29, -4,
    -38, 34, -61, -60, -4, -34, -69, 55, 74, 15, -16, -85, -34, 23, 43, -12,
    -20, 61, -56, 72, -19, 11, 4, 25, -3, 83, 14, 91, 100, -27, -53, 91,
    60, -80, -19, -101, -87, 7, 13, 8, -38, 73, 0, -69, -17, 9, 22, -77,
    22, -61, -87, -62, 77, 74, 72, 46, 52, -23, -59, 40, -56, -71, -37, 7,
    44, -39, -33, 15, -50, -69, 70, -13, 90, 89, 67, 79, 7, 25, 55, 0,
    19, 70, -38, -50, -38, -58, 1, 55, 55, 27, -80, -66, -33, -30, -8, -99,
];
const S1: f32 = 2.140084464e-05;
const B1: [f32; 32] = [
    0.122366, -0.190714, -0.095854, -0.123824, 0.196849, -0.246349, 0.162468, -0.008404,
    0.034678, 0.107797, 0.028251, 0.213632, 0.231780, -0.168038, 0.127126, 0.024772,
    -0.004077, 0.104162, 0.050399, -0.075329, -0.004193, 0.200709, 0.220703, 0.054132,
    -0.281587, 0.040516, -0.170240, 0.249204, -0.183928, -0.046523, 0.023442, 0.003701,
];

const W2: [i8; 512] = [
    92, 8, 75, 25, 127, 0, 5, 41, 19, 88, -44, -21, 67, -11, -29, 85,
    91, 85, 12, -68, -94, -73, -68, -30, -51, -88, -51, -95, -36, 74, 110, -16,
    -25, 46, -42, -41, 53, -75, 10, 76, 15, 23, -50, -1, 5, 21, 33, 75,
    -65, 3, -43, -68, -7, -76, 60, 10, -46, 45, -81, -33, -17, -73, -55, -14,
    74, 83, 57, -13, -118, 77, -23, 2, 20, -100, 26, 80, -25, -4, 9, -48,
    -24, -20, -11, 38, -68, 58, -30, -25, 25, 93, -23, -9, -86, -105, -98, 23,
    0, -80, 61, 18, -90, -34, 7, -18, -42, -47, 40, -65, 53, -27, -12, 67,
    12, -75, -14, 57, -89, -2, -100, 22, 53, -24, 37, -18, 58, -90, -18, 58,
    88, 44, -64, 107, -68, -31, -92, -14, 50, -13, 2, 25, -27, 89, -14, -27,
    -95, -9, 27, 86, 41, 94, 25, 51, 41, 76, -48, 98, 37, -33, -53, -55,
    16, -70, 43, -14, -30, 34, -4, 39, 77, -50, 44, 94, 50, -105, -102, -28,
    -1, 35, 24, 61, -74, -13, 21, -75, -66, -68, 59, -104, -80, 76, 72, 57,
    -83, -63, 25, 69, 33, 1, 13, 81, -74, -56, 38, -78, -66, 55, 10, 28,
    -54, -21, 70, -70, -9, 24, -80, 64, -51, -33, -23, -75, -94, 31, 1, -92,
    -72, 85, 16, 50, -68, -52, -28, -16, -76, -9, -9, -28, -5, -33, 24, 24,
    -61, -102, 36, 4, -47, 67, -57, 41, 21, -81, 55, -95, -61, -29, -75, 71,
    -9, 34, -81, 75, -46, -64, -28, 42, 70, -71, 43, 19, 21, 50, 105, -19,
    19, 88, -22, 84, 76, 127, -71, -24, -40, 0, 51, -8, 51, -79, 28, -17,
    -92, -47, -81, 43, -73, -17, 6, -47, 11, -99, -79, -96, -44, -40, -1, -16,
    24, 61, 31, -52, -90, 19, -61, 26, 47, 25, 80, 64, 9, -79, 55, -53,
    -54, 72, 52, 36, -7, -84, -20, 82, 10, -6, -34, -44, 37, 5, 50, -23,
    23, 22, 5, 40, 51, 68, 48, -34, -90, 4, -1, -37, -25, -9, 45, 14,
    -54, -35, -46, -24, 54, 26, 61, 0, -9, 8, -108, -18, -31, -53, -86, 66,
    48, 14, 73, -59, -24, 14, -40, -41, -89, 11, -52, -21, 69, -47, -54, 35,
    -25, -7, 105, -105, 1, -33, 1, -41, 8, 71, -10, 10, -35, -33, -65, -28,
    -43, 35, -63, -74, -87, 33, -53, -17, 95, 6, 49, -94, -41, 18, 105, -27,
    -49, 1, -45, -60, 13, 96, 43, -15, 52, 3, 16, 63, 50, -45, 20, -3,
    -7, 69, 79, 101, -1, -24, 47, 90, -58, -15, -59, 19, 50, 7, 29, 54,
    1, -72, 91, -85, 27, 31, 12, -81, 77, -11, -62, 50, -18, -53, -83, -23,
    -10, -8, 31, -54, -79, 6, 15, 64, -35, 22, 49, 51, -64, -8, -37, -39,
    63, -13, 59, -92, 50, -30, 60, -38, 16, -46, -18, 111, 69, -58, -53, 0,
    -43, 82, 10, 33, -62, -35, 18, 48, 46, -46, 83, -10, -38, -15, 121, 15,
];
const S2: f32 = 6.439301413e-05;
const B2: [f32; 16] = [
    0.054038, -0.073566, -0.061571, -0.179458, -0.155824, 0.152450, 0.113065, 0.134779,
    -0.126493, 0.060878, -0.137070, 0.056609, 0.208415, 0.193580, 0.183866, 0.167776,
];

const W3: [i8; 16] = [
    41, 51, -52, 20, -49, 23, -81, -15, -101, -23, -59, -81, 74, 91, 127, 88,
];
const S3: f32 = 7.070694852e-05;
const B3: f32 = -0.074720;

#[inline]
pub fn score_plane(feat: &[f64; NUM_FEATURES]) -> f64 {
    let mut xq = [0i32; NUM_FEATURES];
    for i in 0..NUM_FEATURES {
        xq[i] = (feat[i] * 127.0).round().clamp(-127.0, 127.0) as i32;
    }

    let mut h1q = [0i32; 32];
    for o in 0..32 {
        let row = o * 16;
        let mut acc = 0i32;
        for i in 0..16 {
            acc += xq[i] * (W1[row + i] as i32);
        }
        let v = (acc as f32) * S1 + B1[o];
        if v > 0.0 {
            h1q[o] = (v * 32.0).round().clamp(0.0, 127.0) as i32;
        }
    }

    let mut h2q = [0i32; 16];
    for o in 0..16 {
        let row = o * 32;
        let mut acc = 0i32;
        for i in 0..32 {
            acc += h1q[i] * (W2[row + i] as i32);
        }
        let v = (acc as f32) * S2 + B2[o];
        if v > 0.0 {
            h2q[o] = (v * 32.0).round().clamp(0.0, 127.0) as i32;
        }
    }

    let mut out_acc = 0i32;
    for i in 0..16 {
        out_acc += h2q[i] * (W3[i] as i32);
    }
    ((out_acc as f32) * S3 + B3) as f64
}
