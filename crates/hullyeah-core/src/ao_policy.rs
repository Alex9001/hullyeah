//! Pure-Rust zero-dependency `int8`-quantized Multi-Cone SDF-AO Calibrator (`16 -> 24 -> 12 -> 1`,
//! ~844 B `int8`).
//!
//! Replaces hand-tuned 4-tap axial SDF AO + noisy 6-ray contact BVH blending with a 100%
//! noise-free, rotation-invariant 13-tap 3D hemisphere SDF cone descriptor calibrated directly
//! against 64-spp cosine-weighted hemisphere BVH Monte Carlo ground truth.

use crate::bake::SdfGrid;
use crate::math::{Aabb, Vec3};

pub const AO_FEATURES: usize = 16;

/// Optimal 5-compare sorting network for 4 `f64` values (ascending).
#[inline]
fn sort4(mut v: [f64; 4]) -> [f64; 4] {
    if v[0] > v[1] { v.swap(0, 1); }
    if v[2] > v[3] { v.swap(2, 3); }
    if v[0] > v[2] { v.swap(0, 2); }
    if v[1] > v[3] { v.swap(1, 3); }
    if v[1] > v[2] { v.swap(1, 2); }
    v
}

/// Extract 16 zero-allocation, rotation-invariant hemisphere SDF cone & cavity context features
/// for surface point `p_hi` with high-poly normal `n_hi` and low-poly normal `n_low`.
#[inline]
pub fn extract_ao_features(
    sdf: &SdfGrid,
    bb: &Aabb,
    p_hi: Vec3,
    n_hi: Vec3,
    n_low: Vec3,
    ao_radius: f64,
) -> [f64; AO_FEATURES] {
    let inv_15 = 1.0 / 1.5;

    // 1) 4 axial SDF taps along surface normal `n_hi`
    const AXIAL_R: [f64; 4] = [0.06, 0.16, 0.36, 0.75];
    let mut ax = [0.0_f64; 4];
    for k in 0..4 {
        let r = AXIAL_R[k] * ao_radius;
        ax[k] = (sdf.sample(p_hi + n_hi * r) / r).clamp(0.0, 1.5) * inv_15;
    }

    // Orthonormal tangent basis around `n_hi`
    let up = if n_hi.z.abs() < 0.9 {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let t = up.cross(n_hi).norm();
    let b = n_hi.cross(t).norm();

    // 2) 4 tilted mid-ring taps (45° off normal, azimuths 0/90/180/270°), sorted for azimuth invariance
    let r_mid = 0.22 * ao_radius;
    const C45: f64 = 0.7071067811865476;
    let mid_dirs = [
        n_hi * C45 + t * C45,
        n_hi * C45 - t * C45,
        n_hi * C45 + b * C45,
        n_hi * C45 - b * C45,
    ];
    let mut mid_v = [0.0_f64; 4];
    for k in 0..4 {
        mid_v[k] = (sdf.sample(p_hi + mid_dirs[k] * r_mid) / r_mid).clamp(0.0, 1.5) * inv_15;
    }
    let ms = sort4(mid_v);

    // 3) 4 tilted far-ring taps (55° off normal, azimuths 45/135/225/315°), sorted for azimuth invariance
    let r_far = 0.55 * ao_radius;
    const C55: f64 = 0.573576436351046;
    const S55_DIAG: f64 = 0.5792279653395693; // sin(55°) * cos(45°)
    let far_dirs = [
        n_hi * C55 + (t + b) * S55_DIAG,
        n_hi * C55 + (t - b) * S55_DIAG,
        n_hi * C55 + (b - t) * S55_DIAG,
        n_hi * C55 - (t + b) * S55_DIAG,
    ];
    let mut far_v = [0.0_f64; 4];
    for k in 0..4 {
        far_v[k] = (sdf.sample(p_hi + far_dirs[k] * r_far) / r_far).clamp(0.0, 1.5) * inv_15;
    }
    let fs = sort4(far_v);

    // 4) Sub-voxel near probe + voxel resolution ratio + normal alignment + cavity bbox depth
    let r_near = (sdf.voxel * 1.5).max(1e-5);
    let d_near = (sdf.sample(p_hi + n_hi * r_near) / r_near).clamp(0.0, 1.5) * inv_15;
    let voxel_ratio = (sdf.voxel / ao_radius.max(1e-5) * 4.0).clamp(0.0, 1.0);
    let n_align = n_hi.dot(n_low).clamp(0.0, 1.0);

    let sz = bb.size();
    let rx = ((p_hi.x - bb.min.x) / sz.x.max(1e-5)).clamp(0.0, 1.0);
    let ry = ((p_hi.y - bb.min.y) / sz.y.max(1e-5)).clamp(0.0, 1.0);
    let rz = ((p_hi.z - bb.min.z) / sz.z.max(1e-5)).clamp(0.0, 1.0);
    let bbox_interior = (rx.min(1.0 - rx).min(ry.min(1.0 - ry)).min(rz.min(1.0 - rz)) * 2.0).clamp(0.0, 1.0);

    [
        ax[0], ax[1], ax[2], ax[3],
        ms[0], ms[1], ms[2], ms[3],
        fs[0], fs[1], fs[2], fs[3],
        d_near,
        voxel_ratio,
        n_align,
        bbox_interior,
    ]
}

// === AO_POLICY_WEIGHTS_START ===
// Compiled-in `int8` Multi-Cone SDF-AO Calibrator (844 B): trained on 289 disjoint Forma meshes (184224 64-spp surface samples).
// Val MAE = 0.0374 (fp32 = 0.0365, vs Fast-SDF-AO baseline 0.0548) · Pearson r = 0.9480 (vs baseline 0.8742).

const AW1: [i8; 384] = [
    22, 20, 9, 15, -21, -1, 11, 36, 24, -34, 24, -1, 27, -25, 17, 8,
    24, 7, -12, 58, -41, -15, -8, -68, -16, -3, 37, -86, 8, 102, 27, 36,
    7, -3, -11, 4, -3, 7, -4, -11, -1, -10, 1, 9, 4, -13, 4, -3,
    -8, -36, -53, -16, -40, -55, -6, 92, -42, 6, 1, 83, -4, -40, 15, 25,
    35, 26, 6, -79, -5, 42, 15, 52, 24, -53, -1, -71, 19, -53, -1, -6,
    -8, -11, 9, -6, 10, -4, 9, -12, -8, 5, 3, -4, 10, 11, -12, -9,
    9, -16, -35, -11, -13, -42, -18, 22, -41, -3, -11, 46, -18, 29, 35, 25,
    5, -15, -11, -5, 3, -14, -7, -10, 0, -6, -1, -11, -11, -9, -6, -13,
    20, 3, 23, 17, -24, 14, 3, 2, 3, -25, 20, -23, 15, -21, 20, -6,
    19, 14, 2, 51, -4, -4, 3, -72, 7, -7, 57, -80, 24, 110, 14, 34,
    32, 22, 11, -32, 17, 27, 31, 26, 37, 26, -15, -42, 17, 12, 1, -44,
    -14, 3, 10, -17, 2, 6, 1, -8, 6, 6, 4, -5, -6, 0, -5, -6,
    27, 27, 16, -30, -15, 13, 36, 20, -33, -4, 17, -12, 15, -9, -3, -2,
    -7, 3, 8, 5, -16, -12, -4, 14, 0, -6, 5, -8, -12, 10, -9, -5,
    6, 45, 29, 7, 59, -5, 3, 14, 38, -6, 0, 40, 19, -61, -7, 9,
    7, -8, -3, -9, -3, -11, -10, 5, -5, 10, -5, -12, -3, -8, -5, -15,
    25, 5, 22, 67, 35, -22, -25, -95, -8, 1, -6, -86, -3, 127, 23, 9,
    22, 18, 23, 13, -48, -7, 24, -14, -9, -39, 21, -43, 10, 7, 0, 43,
    13, -3, -2, -7, -15, -16, 6, -9, -10, -1, -5, -5, 1, -3, -6, -8,
    5, 22, 14, -9, 5, 26, 36, 24, 20, 13, 11, -13, 28, -17, 3, -23,
    -11, -3, 12, 8, -10, -13, -11, -16, -12, -4, 11, 3, -12, -13, 8, -12,
    -2, 8, -7, -2, -1, -4, -8, -14, -13, -9, 16, -8, -11, 4, 4, 9,
    30, 45, 12, 73, 9, 24, 31, -55, -96, -51, 10, -66, 24, 60, 10, 2,
    -3, -11, 30, -7, -32, 15, 10, -21, 40, 19, 18, -65, 19, 0, 22, 43,
];
const AS1: f32 = 1.222614361e-04;
const AB1: [f32; 24] = [
    -0.165981, 0.510785, -0.301297, 0.700818, 0.094949, -0.054359, 0.803173, -0.103988,
    0.083315, 0.259919, -0.158516, -0.177305, -0.343496, -0.004431, -0.321786, -0.115184,
    0.213626, 0.156428, 0.019874, -0.385736, -0.061399, -0.225935, -0.335632, -0.295633,
];
const AA1: f32 = 58.131919;

const AW2: [i8; 288] = [
    -8, 20, -3, -13, 35, 2, 11, -3, -2, 20, -19, -3, -18, -3, -14, 4,
    42, 5, -1, -14, -2, 2, 20, 1, 1, 10, -3, -18, -55, 0, -16, 1,
    10, 9, 18, 4, 13, -2, -19, 5, 10, 6, -1, 2, -5, 1, 10, 29,
    -3, 5, 0, -4, -1, 2, 2, -5, 1, -5, -7, -4, 5, 5, 4, 4,
    4, -2, -4, 2, -3, -4, -3, 1, 10, 18, -1, 5, -42, -4, 3, -1,
    9, 22, -4, 1, 9, 1, -5, 0, 18, 22, -2, -7, -2, -3, 31, 34,
    8, 19, -2, -20, -41, -1, -8, -6, 6, 8, -1, -7, 10, -5, -1, 0,
    21, 15, -1, 3, 5, -6, 24, 27, 1, 0, 1, -6, -4, 6, 3, 0,
    -7, -1, -6, 5, -5, -1, -1, 1, 5, 0, 4, 4, 5, -2, -1, 1,
    -3, 2, -3, -5, 2, 1, 1, 7, 3, 5, -1, -6, -5, -5, -6, -3,
    -7, -7, -4, -8, -4, 3, 4, -3, -5, 0, -3, -6, 1, -6, -2, 6,
    -2, -1, -7, 0, -3, 2, 0, 6, -8, -3, -3, -8, -1, -6, 2, -2,
    1, 6, -4, -114, -127, -6, -65, -1, 10, 22, 17, -5, 9, 7, 19, 0,
    25, 1, -2, 13, -2, 0, 15, 20, 0, -4, -1, 3, -6, 2, -4, -3,
    3, 5, -2, -3, -6, -3, -6, -2, 1, -6, 6, 4, -6, -3, 2, -1,
    -2, -4, 4, -3, 4, 0, 3, 5, -2, -5, -2, 5, -6, 1, -8, 3,
    1, -1, 3, -1, 4, -5, -2, 2, 4, 0, -7, 2, -3, -1, -3, -1,
    2, -2, -7, 2, -5, 5, -9, -2, -10, -6, 2, 3, 1, 6, -2, 1,
];
const AS2: f32 = 5.300803771e-04;
const AB2: [f32; 12] = [
    0.474539, 0.377983, -0.156918, 0.271508, 0.226556, -0.122099, -0.133001, -0.265826,
    -0.189726, -0.165108, 0.047152, -0.019707,
];
const AA2: f32 = 23.275076;

const AW3: [i8; 12] = [
    -127, 67, 2, 50, 52, -21, 19, 13, 127, -22, -6, 0,
];
const AS3: f32 = 5.244897550e-04;
const AB3: f32 = 0.015551;

/// Predict calibrated, noise-free cosine-weighted hemisphere AO in `[0.0, 1.0]`.
#[inline]
pub fn predict_sdf_ao(feat: &[f64; AO_FEATURES]) -> f64 {
    let mut xq = [0i32; AO_FEATURES];
    for i in 0..AO_FEATURES {
        xq[i] = (feat[i] * 127.0).round().clamp(-127.0, 127.0) as i32;
    }
    let mut h1q = [0i32; 24];
    for o in 0..24 {
        let row = o * 16;
        let mut acc = 0i32;
        for i in 0..16 {
            acc += xq[i] * (AW1[row + i] as i32);
        }
        let v = (acc as f32) * AS1 + AB1[o];
        if v > 0.0 {
            h1q[o] = (v * AA1).round().clamp(0.0, 127.0) as i32;
        }
    }
    let mut h2q = [0i32; 12];
    for o in 0..12 {
        let row = o * 24;
        let mut acc = 0i32;
        for i in 0..24 {
            acc += h1q[i] * (AW2[row + i] as i32);
        }
        let v = (acc as f32) * AS2 + AB2[o];
        if v > 0.0 {
            h2q[o] = (v * AA2).round().clamp(0.0, 127.0) as i32;
        }
    }
    let mut acc = 0i32;
    for i in 0..12 {
        acc += h2q[i] * (AW3[i] as i32);
    }
    let logit = (((acc as f32) * AS3 + AB3) as f64).clamp(-12.0, 12.0);
    1.0 / (1.0 + (-logit).exp())
}
// === AO_POLICY_WEIGHTS_END ===
