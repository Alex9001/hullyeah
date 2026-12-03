//! Pure-Rust zero-GPU CPU baker for glTF 2.0 tangent-space normal maps & Fast-SDF-AO / ray-traced AO maps.
//!
//! Default AO uses a pure-Rust CPU port of `Fast-SDF-AO` (3D exact Felzenszwalb-Huttenlocher EDT
//! distance field + 4-tap SDF cone occlusion + 1-Lipschitz empty-sphere skip + short-range Contact BVH),
//! eliminating Monte Carlo grain while running dramatically faster than brute-force hemisphere raytracing.

use crate::bvh::TriBvh;
use crate::io::encode_png;
use crate::math::{Aabb, Vec2, Vec3};
use crate::mesh::{BakeReport, Mesh};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AoMode {
    /// Fast-SDF-AO Hybrid: 3D exact EDT distance field + 4-tap SDF AO + 1-Lipschitz empty-sphere skip + short Contact BVH.
    FastSdf,
    /// Pure Monte Carlo cosine-weighted hemisphere BVH raytracing.
    Raytrace,
}

/// Compact 3D isotropic Euclidean Unsigned Distance Field built in O(N^3) via exact separable EDT.
struct SdfGrid {
    nx: usize,
    ny: usize,
    nz: usize,
    min: Vec3,
    voxel: f64,
    inv_voxel: f64,
    data: Vec<f32>,
}

impl SdfGrid {
    fn build(mesh: &Mesh, target_dim: usize) -> Self {
        let bb = mesh.aabb();
        let sz = bb.size();
        let max_axis = sz.x.max(sz.y).max(sz.z).max(1e-4);
        let pad = max_axis * 0.12;
        let min = bb.min - Vec3::new(pad, pad, pad);
        let span = sz + Vec3::new(2.0 * pad, 2.0 * pad, 2.0 * pad);
        let max_span = span.x.max(span.y).max(span.z).max(1e-4);

        let dim = target_dim.clamp(24, 64);
        let voxel = max_span / (dim - 1) as f64;
        let inv_voxel = 1.0 / voxel;
        let nx = ((span.x * inv_voxel).ceil() as usize + 1).clamp(8, dim + 2);
        let ny = ((span.y * inv_voxel).ceil() as usize + 1).clamp(8, dim + 2);
        let nz = ((span.z * inv_voxel).ceil() as usize + 1).clamp(8, dim + 2);

        const INF: f32 = 1e18;
        let total = nx * ny * nz;
        let mut d2 = vec![INF; total];

        // Rasterize every triangle surface into the 3D grid with sub-voxel sampling
        let step = voxel * 0.45;
        for &t in &mesh.tris {
            let a = mesh.verts[t[0]];
            let b = mesh.verts[t[1]];
            let c = mesh.verts[t[2]];
            let ab = (b - a).len();
            let ac = (c - a).len();
            let bc = (c - b).len();
            let max_e = ab.max(ac).max(bc);
            let n_sub = ((max_e / step).ceil() as usize).clamp(1, 24);
            let inv_n = 1.0 / n_sub as f64;

            for i in 0..=n_sub {
                let u = i as f64 * inv_n;
                for j in 0..=(n_sub - i) {
                    let v = j as f64 * inv_n;
                    let w = 1.0 - u - v;
                    let p = a * w + b * u + c * v;
                    let fx = (p.x - min.x) * inv_voxel;
                    let fy = (p.y - min.y) * inv_voxel;
                    let fz = (p.z - min.z) * inv_voxel;
                    let ix = (fx.round() as isize).clamp(0, (nx - 1) as isize) as usize;
                    let iy = (fy.round() as isize).clamp(0, (ny - 1) as isize) as usize;
                    let iz = (fz.round() as isize).clamp(0, (nz - 1) as isize) as usize;
                    let dx = (ix as f64 - fx) as f32;
                    let dy = (iy as f64 - fy) as f32;
                    let dz = (iz as f64 - fz) as f32;
                    let local_d2 = dx * dx + dy * dy + dz * dz;
                    let idx = (iz * ny + iy) * nx + ix;
                    if local_d2 < d2[idx] {
                        d2[idx] = local_d2;
                    }
                }
            }
        }

        // Exact 3-pass separable Felzenszwalb-Huttenlocher 1D squared Euclidean Distance Transform
        let max_d = nx.max(ny).max(nz);
        let mut f_buf = vec![0.0f32; max_d];
        let mut out_buf = vec![0.0f32; max_d];
        let mut v_idx = vec![0usize; max_d];
        let mut z_dom = vec![0.0f32; max_d + 1];

        // Pass 1: X
        for z in 0..nz {
            for y in 0..ny {
                let row = (z * ny + y) * nx;
                f_buf[..nx].copy_from_slice(&d2[row..row + nx]);
                edt_1d(&f_buf[..nx], &mut out_buf[..nx], &mut v_idx, &mut z_dom);
                d2[row..row + nx].copy_from_slice(&out_buf[..nx]);
            }
        }
        // Pass 2: Y
        for z in 0..nz {
            for x in 0..nx {
                for y in 0..ny {
                    f_buf[y] = d2[(z * ny + y) * nx + x];
                }
                edt_1d(&f_buf[..ny], &mut out_buf[..ny], &mut v_idx, &mut z_dom);
                for y in 0..ny {
                    d2[(z * ny + y) * nx + x] = out_buf[y];
                }
            }
        }
        // Pass 3: Z
        for y in 0..ny {
            for x in 0..nx {
                for z in 0..nz {
                    f_buf[z] = d2[(z * ny + y) * nx + x];
                }
                edt_1d(&f_buf[..nz], &mut out_buf[..nz], &mut v_idx, &mut z_dom);
                for z in 0..nz {
                    d2[(z * ny + y) * nx + x] = out_buf[z];
                }
            }
        }

        // Convert squared voxel distances to world-space meters
        let v_f32 = voxel as f32;
        for val in &mut d2 {
            *val = val.max(0.0).sqrt() * v_f32;
        }

        Self { nx, ny, nz, min, voxel, inv_voxel, data: d2 }
    }

    /// Trilinearly sample world-space unsigned distance; points outside grid add exact box distance (1-Lipschitz).
    #[inline]
    fn sample(&self, p: Vec3) -> f64 {
        let gx = (p.x - self.min.x) * self.inv_voxel;
        let gy = (p.y - self.min.y) * self.inv_voxel;
        let gz = (p.z - self.min.z) * self.inv_voxel;

        let mx = (self.nx - 1) as f64;
        let my = (self.ny - 1) as f64;
        let mz = (self.nz - 1) as f64;

        let cx = gx.clamp(0.0, mx);
        let cy = gy.clamp(0.0, my);
        let cz = gz.clamp(0.0, mz);

        let extra = if gx != cx || gy != cy || gz != cz {
            let dx = (gx - cx) * self.voxel;
            let dy = (gy - cy) * self.voxel;
            let dz = (gz - cz) * self.voxel;
            (dx * dx + dy * dy + dz * dz).sqrt()
        } else {
            0.0
        };

        let x0 = (cx.floor() as usize).min(self.nx - 2);
        let y0 = (cy.floor() as usize).min(self.ny - 2);
        let z0 = (cz.floor() as usize).min(self.nz - 2);
        let tx = cx - x0 as f64;
        let ty = cy - y0 as f64;
        let tz = cz - z0 as f64;

        let idx = |x: usize, y: usize, z: usize| -> f64 {
            self.data[(z * self.ny + y) * self.nx + x] as f64
        };
        let c000 = idx(x0, y0, z0);
        let c100 = idx(x0 + 1, y0, z0);
        let c010 = idx(x0, y0 + 1, z0);
        let c110 = idx(x0 + 1, y0 + 1, z0);
        let c001 = idx(x0, y0, z0 + 1);
        let c101 = idx(x0 + 1, y0, z0 + 1);
        let c011 = idx(x0, y0 + 1, z0 + 1);
        let c111 = idx(x0 + 1, y0 + 1, z0 + 1);

        let c00 = c000 + (c100 - c000) * tx;
        let c10 = c010 + (c110 - c010) * tx;
        let c01 = c001 + (c101 - c001) * tx;
        let c11 = c011 + (c111 - c011) * tx;
        let c0 = c00 + (c10 - c00) * ty;
        let c1 = c01 + (c11 - c01) * ty;
        c0 + (c1 - c0) * tz + extra
    }
}

/// Exact 1D squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher 2012).
fn edt_1d(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in 1..n {
        let fq = f[q];
        if fq >= 1e17 {
            continue;
        }
        loop {
            let vk = v[k];
            let fvk = f[vk];
            let s = if fvk >= 1e17 {
                f32::NEG_INFINITY
            } else {
                ((fq + (q * q) as f32) - (fvk + (vk * vk) as f32)) / (2.0 * (q as f32 - vk as f32))
            };
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    let mut ki = 0usize;
    for q in 0..n {
        let qf = q as f32;
        while z[ki + 1] < qf {
            ki += 1;
        }
        let dq = qf - v[ki] as f32;
        out[q] = dq * dq + f[v[ki]];
    }
}

/// Bakes a glTF 2.0 tangent-space Normal Map and Ambient Occlusion Map from `high` onto UV-mapped `low`.
pub fn bake_pbr_maps(low: &Mesh, high: &Mesh, resolution: u32, samples: usize) -> Result<BakeReport, String> {
    bake_pbr_maps_with_mode(low, high, resolution, samples, AoMode::FastSdf)
}

pub fn bake_pbr_maps_with_mode(
    low: &Mesh,
    high: &Mesh,
    resolution: u32,
    samples: usize,
    ao_mode: AoMode,
) -> Result<BakeReport, String> {
    if !low.has_uvs() {
        return Err("bake_maps requires UVs on the mesh (run `| uv_pack()` first)".into());
    }
    let res = resolution.clamp(64, 1024);
    let samples = samples.clamp(4, 64);
    let w = res as usize;
    let h = res as usize;

    let bvh = TriBvh::build(high);
    if bvh.is_empty() {
        return Err("bake_maps source mesh has no triangles".into());
    }

    let sdf_opt = if ao_mode == AoMode::FastSdf {
        Some(SdfGrid::build(high, 48))
    } else {
        None
    };

    let bb: Aabb = low.aabb();
    let diag = bb.size().len().max(1e-4);
    let max_ray_dist = diag * 0.08;
    let ao_radius = diag * 0.40;
    let ray_eps = diag * 4.0e-3;

    // Smooth area-weighted vertex normals on low-poly mesh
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

    // Contact rays for Fast-SDF-AO hybrid (4-6 short rays only in concave creases) or full hemisphere rays for Raytrace
    let contact_samples = if ao_mode == AoMode::FastSdf { samples.min(6) } else { samples };
    let hemi_dirs = fibonacci_cosine_hemisphere(contact_samples);

    let mut norm_rgb = vec![128u8; w * h * 3];
    for p in norm_rgb.chunks_exact_mut(3) {
        p[0] = 128;
        p[1] = 128;
        p[2] = 255;
    }
    let mut ao_rgb = vec![255u8; w * h * 3];
    let mut mask = vec![false; w * h];

    let mut baked_texels = 0usize;
    let mut ao_sum = 0.0_f64;
    let mut normal_delta_deg_sum = 0.0_f64;

    // Fast-SDF-AO 4-tap radii & weights (from wrong-nebula/Fast-SDF-AO)
    const SDF_TAPS: [f64; 4] = [0.142857, 0.428571, 0.714286, 1.0];
    const SDF_WEIGHTS: [f64; 4] = [1.0, 0.816667, 0.633333, 0.45];
    const SDF_WEIGHT_SUM: f64 = 2.9;

    for (ti, &t) in low.tris.iter().enumerate() {
        let p0 = low.verts[t[0]];
        let p1 = low.verts[t[1]];
        let p2 = low.verts[t[2]];

        let n0 = low_vnorms[t[0]];
        let n1 = low_vnorms[t[1]];
        let n2 = low_vnorms[t[2]];

        // glTF UV coordinates: u = uv.x, v_gltf = 1.0 - uv.y (matches PNG row 0 at top)
        let uv_raw = low.uvs[ti];
        let uv0 = Vec2::new(uv_raw[0].x, 1.0 - uv_raw[0].y);
        let uv1 = Vec2::new(uv_raw[1].x, 1.0 - uv_raw[1].y);
        let uv2 = Vec2::new(uv_raw[2].x, 1.0 - uv_raw[2].y);

        let (tri_t, tri_b_raw) = compute_tri_tangent(p0, p1, p2, uv0, uv1, uv2);

        let x0 = uv0.x * w as f64;
        let y0 = uv0.y * h as f64;
        let x1 = uv1.x * w as f64;
        let y1 = uv1.y * h as f64;
        let x2 = uv2.x * w as f64;
        let y2 = uv2.y * h as f64;

        let min_x = (x0.min(x1).min(x2).floor() as isize).clamp(0, (w - 1) as isize) as usize;
        let max_x = (x0.max(x1).max(x2).ceil() as isize).clamp(0, (w - 1) as isize) as usize;
        let min_y = (y0.min(y1).min(y2).floor() as isize).clamp(0, (h - 1) as isize) as usize;
        let max_y = (y0.max(y1).max(y2).ceil() as isize).clamp(0, (h - 1) as isize) as usize;

        let denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if denom.abs() < 1e-10 {
            continue;
        }
        let inv_denom = 1.0 / denom;

        for py in min_y..=max_y {
            let cy = py as f64 + 0.5;
            for px in min_x..=max_x {
                let cx = px as f64 + 0.5;
                let w0 = ((y1 - y2) * (cx - x2) + (x2 - x1) * (cy - y2)) * inv_denom;
                let w1 = ((y2 - y0) * (cx - x2) + (x0 - x2) * (cy - y2)) * inv_denom;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                    continue;
                }

                let idx = py * w + px;
                let pos = p0 * w0 + p1 * w1 + p2 * w2;
                let n_low_raw = n0 * w0 + n1 * w1 + n2 * w2;
                let n_low = if n_low_raw.len_sq() > 1e-18 { n_low_raw.norm() } else { Vec3::new(0.0, 0.0, 1.0) };

                // Gram-Schmidt orthonormal tangent frame (matches glTF TANGENT VEC4)
                let t_orth = tri_t - n_low * n_low.dot(tri_t);
                let t_vec = if t_orth.len_sq() > 1e-14 {
                    t_orth.norm()
                } else {
                    let up = if n_low.z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.0) };
                    up.cross(n_low).norm()
                };
                let handedness = if n_low.cross(t_vec).dot(tri_b_raw) < 0.0 { -1.0 } else { 1.0 };
                let b_vec = n_low.cross(t_vec) * handedness;

                // Cage-free high-to-low surface projection
                let (p_hi, n_hi) = project_to_high(&bvh, pos, n_low, max_ray_dist);

                // Tangent-space normal map encoding
                let ts_x = n_hi.dot(t_vec).clamp(-1.0, 1.0);
                let ts_y = n_hi.dot(b_vec).clamp(-1.0, 1.0);
                let ts_z = n_hi.dot(n_low).clamp(-1.0, 1.0);
                let ts_len = (ts_x * ts_x + ts_y * ts_y + ts_z * ts_z).sqrt().max(1e-8);
                let nx = ts_x / ts_len;
                let ny = ts_y / ts_len;
                let nz = ts_z / ts_len;

                norm_rgb[idx * 3] = ((nx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                norm_rgb[idx * 3 + 1] = ((ny * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                norm_rgb[idx * 3 + 2] = ((nz * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;

                // Ambient Occlusion: Fast-SDF-AO Hybrid (default) or full BVH raytrace
                let ao = if let Some(ref sdf) = sdf_opt {
                    // 1) Fast-SDF-AO 4-tap SDF cone occlusion along surface normal (noise-free, ~60ns!)
                    let bias = sdf.voxel * 0.35;
                    let mut occ_weighted = 0.0;
                    for k in 0..4 {
                        let r = SDF_TAPS[k] * ao_radius;
                        let d = sdf.sample(p_hi + n_hi * r);
                        let occ = ((r - d - bias) / r).clamp(0.0, 1.0);
                        occ_weighted += SDF_WEIGHTS[k] * occ;
                    }
                    let sdf_ao = (1.0 - 0.92 * occ_weighted / SDF_WEIGHT_SUM).clamp(0.0, 1.0);

                    // 2) 1-Lipschitz empty-sphere contact skip:
                    //    If d(p_hi + n_hi * kR) >= kR * 0.85 (or open convex surface), skip BVH completely!
                    let contact_r = (sdf.voxel * 2.0).min(ao_radius * 0.30);
                    let empty_probe = sdf.sample(p_hi + n_hi * contact_r);
                    if sdf_ao >= 0.98 || empty_probe >= contact_r * 0.82 {
                        sdf_ao
                    } else {
                        // Tight crease: run short-range Contact BVH rays (max distance = contact_r * 1.5)
                        let ao_orig = p_hi + n_hi * ray_eps;
                        let up = if n_hi.z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.0) };
                        let ao_t = up.cross(n_hi).norm();
                        let ao_b = n_hi.cross(ao_t).norm();
                        let spin = ((px.wrapping_mul(73856093) ^ py.wrapping_mul(19349663)) & 0xFFFF) as f64
                            * (std::f64::consts::TAU / 65536.0);
                        let (ss, cs) = spin.sin_cos();
                        let mut hits = 0usize;
                        for d in &hemi_dirs {
                            let rx = d.x * cs - d.y * ss;
                            let ry = d.x * ss + d.y * cs;
                            let world_dir = (ao_t * rx + ao_b * ry + n_hi * d.z).norm();
                            if bvh.any_hit(ao_orig, world_dir, ray_eps, contact_r * 1.5) {
                                hits += 1;
                            }
                        }
                        let contact_ao = 1.0 - (hits as f64 / hemi_dirs.len() as f64);
                        sdf_ao.min(0.55 * sdf_ao + 0.45 * contact_ao)
                    }
                } else {
                    // Brute-force Monte Carlo hemisphere BVH raytracing
                    let ao_orig = p_hi + n_hi * ray_eps;
                    let up = if n_hi.z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.0) };
                    let ao_t = up.cross(n_hi).norm();
                    let ao_b = n_hi.cross(ao_t).norm();
                    let spin = ((px.wrapping_mul(73856093) ^ py.wrapping_mul(19349663)) & 0xFFFF) as f64
                        * (std::f64::consts::TAU / 65536.0);
                    let (ss, cs) = spin.sin_cos();
                    let mut hits = 0usize;
                    for d in &hemi_dirs {
                        let rx = d.x * cs - d.y * ss;
                        let ry = d.x * ss + d.y * cs;
                        let world_dir = (ao_t * rx + ao_b * ry + n_hi * d.z).norm();
                        if bvh.any_hit(ao_orig, world_dir, ray_eps * 0.5, ao_radius) {
                            hits += 1;
                        }
                    }
                    1.0 - (hits as f64 / hemi_dirs.len() as f64)
                };

                let ao_u8 = (ao.clamp(0.0, 1.0) * 255.0).round() as u8;
                ao_rgb[idx * 3] = ao_u8;
                ao_rgb[idx * 3 + 1] = ao_u8;
                ao_rgb[idx * 3 + 2] = ao_u8;

                if !mask[idx] {
                    mask[idx] = true;
                    baked_texels += 1;
                    ao_sum += ao;
                    normal_delta_deg_sum += nz.clamp(-1.0, 1.0).acos().to_degrees();
                }
            }
        }
    }

    // Flood-fill gutter dilation (8 passes) so mipmaps never bleed background seams
    dilate_gutter(&mut norm_rgb, &mut ao_rgb, &mut mask, w, h, 8);

    let normal_png = encode_png(res, res, &norm_rgb);
    let ao_png = encode_png(res, res, &ao_rgb);
    let denom_t = baked_texels.max(1) as f64;

    Ok(BakeReport {
        resolution: res,
        samples,
        baked_texels,
        mean_ao: ao_sum / denom_t,
        mean_normal_delta_deg: normal_delta_deg_sum / denom_t,
        normal_png,
        ao_png,
    })
}

fn project_to_high(bvh: &TriBvh, pos: Vec3, n_low: Vec3, max_dist: f64) -> (Vec3, Vec3) {
    let ray_start = pos + n_low * max_dist;
    let ray_dir = n_low * -1.0;
    if let Some((t, nh, _)) = bvh.ray_hit(ray_start, ray_dir, 0.0, max_dist * 2.0) {
        if nh.dot(n_low) > 0.05 {
            return (ray_start + ray_dir * t, nh);
        }
    }
    if let Some((pt, nh, _, _)) = bvh.closest_point(pos) {
        if nh.dot(n_low) >= 0.0 {
            return (pt, nh);
        }
        return (pt, nh * -1.0);
    }
    (pos, n_low)
}

fn compute_tri_tangent(p0: Vec3, p1: Vec3, p2: Vec3, uv0: Vec2, uv1: Vec2, uv2: Vec2) -> (Vec3, Vec3) {
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let du1 = uv1.x - uv0.x;
    let dv1 = uv1.y - uv0.y;
    let du2 = uv2.x - uv0.x;
    let dv2 = uv2.y - uv0.y;
    let det = du1 * dv2 - du2 * dv1;
    if det.abs() < 1e-12 {
        let n = e1.cross(e2).norm();
        let up = if n.z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.0) };
        let t = up.cross(n).norm();
        return (t, n.cross(t).norm());
    }
    let f = 1.0 / det;
    let t = (e1 * dv2 - e2 * dv1) * f;
    let b = (e2 * du1 - e1 * du2) * f;
    (t.norm(), b.norm())
}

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

fn dilate_gutter(norm: &mut [u8], ao: &mut [u8], mask: &mut [bool], w: usize, h: usize, passes: usize) {
    let mut next_norm = norm.to_vec();
    let mut next_ao = ao.to_vec();
    let mut next_mask = mask.to_vec();

    for _ in 0..passes {
        let mut changed = false;
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if mask[idx] {
                    continue;
                }
                let mut nr = 0u32;
                let mut ng = 0u32;
                let mut nb = 0u32;
                let mut ar = 0u32;
                let mut cnt = 0u32;
                for dy in -1isize..=1 {
                    let ny = y as isize + dy;
                    if ny < 0 || ny >= h as isize { continue; }
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 { continue; }
                        let nx = x as isize + dx;
                        if nx < 0 || nx >= w as isize { continue; }
                        let nidx = ny as usize * w + nx as usize;
                        if mask[nidx] {
                            nr += norm[nidx * 3] as u32;
                            ng += norm[nidx * 3 + 1] as u32;
                            nb += norm[nidx * 3 + 2] as u32;
                            ar += ao[nidx * 3] as u32;
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    next_norm[idx * 3] = (nr / cnt) as u8;
                    next_norm[idx * 3 + 1] = (ng / cnt) as u8;
                    next_norm[idx * 3 + 2] = (nb / cnt) as u8;
                    let av = (ar / cnt) as u8;
                    next_ao[idx * 3] = av;
                    next_ao[idx * 3 + 1] = av;
                    next_ao[idx * 3 + 2] = av;
                    next_mask[idx] = true;
                    changed = true;
                }
            }
        }
        norm.copy_from_slice(&next_norm);
        ao.copy_from_slice(&next_ao);
        mask.copy_from_slice(&next_mask);
        if !changed {
            break;
        }
    }
}
